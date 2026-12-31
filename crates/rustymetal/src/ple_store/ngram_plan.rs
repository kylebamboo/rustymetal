//! Unified N-gram index plans (`NgramIndexPlan`, `Qwen4PlePlan`, `DeepSeekEngramPlan`),
//! ragged batch token descriptors, and atomic read-only `plan_step` / `commit_step`.

#![deny(unsafe_code)]

use super::addressing::{AddressingError, EngramContextCursor, MAX_ENGRAM_HISTORY};
use crate::qwen4::PleConfig;
use std::collections::BTreeMap;

/// Classification of one batch token position in ragged/multi-lane addressing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TokenStepKind {
    Normal,
    DeadBarrier,
    InactiveBatchPad,
}

/// Single token slot in a batch-major step request.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BatchTokenPos {
    pub lane: usize,
    pub pos: usize,
    pub token: u32,
    pub kind: TokenStepKind,
}

/// Validated Qwen4 PLE addressing plan (checkpoint-driven IDs, never hardcoded).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PlePlan {
    pub table_id: u16,
    pub config: PleConfig,
    pub vocab_size: usize,
    pub image_token_id: Option<u32>,
}

/// Per-layer DeepSeek-V4.1 Engram hash specification (e.g. L1 and L14).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepSeekEngramLayerPlan {
    pub layer_id: usize,
    pub table_id: u16,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

/// Validated DeepSeek-V4.1 multi-layer Engram addressing plan preserving signed `token_map`
/// dead-token monotonic `compressed_pad` lag-latching (`docs/FP_CONTRACT_DEEPSEEK41.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepSeekEngramPlan {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub compressed_vocab_size: u32,
    pub token_map: Vec<i32>,
    pub pad_token_id: usize,
    pub compressed_pad: u64,
    pub layers: Vec<DeepSeekEngramLayerPlan>,
    pub zero_gate_engram_mask: bool,
}

impl DeepSeekEngramPlan {
    pub fn heads_per_token(&self) -> usize {
        self.ngram_size
            .saturating_sub(1)
            .saturating_mul(self.heads_per_ngram)
    }

    pub fn needs_long_history(&self) -> bool {
        self.ngram_size > MAX_ENGRAM_HISTORY + 1
    }

    pub fn validate(
        &self,
        table_row_limits: &BTreeMap<u16, usize>,
    ) -> core::result::Result<(), AddressingError> {
        if self.ngram_size < 2
            || self.heads_per_ngram == 0
            || self.compressed_vocab_size == 0
            || self.token_map.is_empty()
        {
            return Err(AddressingError::InvalidConfig(
                "DeepSeekEngramPlan invalid dimensions".into(),
            ));
        }
        if self.layers.is_empty() {
            return Err(AddressingError::InvalidConfig(
                "DeepSeekEngramPlan requires >= 1 layer".into(),
            ));
        }
        let nh = (self.ngram_size - 1)
            .checked_mul(self.heads_per_ngram)
            .ok_or_else(|| AddressingError::InvalidConfig("DeepSeekEngramPlan n_heads overflow".into()))?;
        let pad_mapped = self
            .token_map
            .get(self.pad_token_id)
            .copied()
            .filter(|&v| v >= 0)
            .ok_or_else(|| {
                AddressingError::InvalidConfig("DeepSeekEngramPlan pad_token_id out of range or dead".into())
            })?;
        if pad_mapped as u64 != self.compressed_pad {
            return Err(AddressingError::InvalidConfig(
                "DeepSeekEngramPlan compressed_pad mismatch".into(),
            ));
        }
        for (raw_id, &cid) in self.token_map.iter().enumerate() {
            if cid >= 0 && (cid as u32) >= self.compressed_vocab_size {
                return Err(AddressingError::InvalidConfig(format!(
                    "DeepSeekEngramPlan token_map[{raw_id}] = {cid} >= compressed_vocab_size {}",
                    self.compressed_vocab_size
                )));
            }
        }
        for layer in &self.layers {
            let &rows = table_row_limits
                .get(&layer.table_id)
                .ok_or(AddressingError::UnknownTable { table_id: layer.table_id })?;
            if layer.multipliers.len() != self.ngram_size
                || layer.head_offsets.len() != nh
                || layer.head_vocab_sizes.len() != nh
            {
                return Err(AddressingError::InvalidConfig(
                    "DeepSeekEngramLayerPlan slice lengths mismatch".into(),
                ));
            }
            for (idx, &m) in layer.multipliers.iter().enumerate() {
                if m & 1 == 0 {
                    return Err(AddressingError::EvenMultiplier { index: idx, value: m });
                }
            }
            for h in 0..nh {
                let (off, vs) = (layer.head_offsets[h], layer.head_vocab_sizes[h]);
                let ok = off
                    .checked_add(vs)
                    .is_some_and(|e| vs >= 2 && e <= i32::MAX as u64 && e <= rows as u64);
                if !ok {
                    return Err(if vs < 2 {
                        AddressingError::NonPrimeHeadModulus { head: h, modulus: vs }
                    } else {
                        AddressingError::RowOutOfRange { row: off.saturating_add(vs), rows }
                    });
                }
            }
        }
        Ok(())
    }
}

/// Unified validated N-gram index plan supporting Qwen4 PLE and DeepSeek-V4.1 Engram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NgramIndexPlan {
    Qwen4(Qwen4PlePlan),
    DeepSeek41(DeepSeekEngramPlan),
}

/// Read-only planned batch step; live cursors are mutated ONLY on [`NgramIndexPlan::commit_step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedStepPlan {
    pub layer_requests: Vec<Vec<(u16, Option<u64>)>>,
    pub next_cursors: Vec<EngramContextCursor>,
    pub next_long_histories: Option<Vec<Vec<u32>>>,
}

impl NgramIndexPlan {
    pub fn validate(
        &self,
        table_row_limits: &BTreeMap<u16, usize>,
    ) -> core::result::Result<(), AddressingError> {
        match self {
            Self::Qwen4(plan) => {
                let &rows = table_row_limits
                    .get(&plan.table_id)
                    .ok_or(AddressingError::UnknownTable { table_id: plan.table_id })?;
                if plan.config.ngram_size > MAX_ENGRAM_HISTORY + 1 {
                    return Err(AddressingError::InvalidConfig("ngram_size > 9".into()));
                }
                if plan.vocab_size == 0 {
                    return Err(AddressingError::InvalidConfig("Qwen4PlePlan vocab_size must be > 0".into()));
                }
                let _ = plan
                    .config
                    .validate(rows)
                    .map_err(|e| AddressingError::InvalidConfig(e.to_string()))?;
                Ok(())
            }
            Self::DeepSeek41(plan) => plan.validate(table_row_limits),
        }
    }

    pub fn layer_count(&self) -> usize {
        match self {
            Self::Qwen4(_) => 1,
            Self::DeepSeek41(p) => p.layers.len(),
        }
    }

    pub fn heads_per_token(&self) -> usize {
        match self {
            Self::Qwen4(p) => p.config.n_heads(),
            Self::DeepSeek41(p) => p.heads_per_token(),
        }
    }

    /// Read-only batch step planning across all configured layers from the same pre-step history.
    pub fn plan_step(
        &self,
        cursors: &[EngramContextCursor],
        long_histories: Option<&[Vec<u32>]>,
        batch: &[BatchTokenPos],
        seq_len: usize,
        table_row_limits: &BTreeMap<u16, usize>,
    ) -> core::result::Result<StagedStepPlan, AddressingError> {
        self.validate(table_row_limits)?;
        self.plan_step_prevalidated(cursors, long_histories, batch, seq_len, table_row_limits)
    }

    /// Crate-private fast path for callers (such as `DeepSeek41` `Engram`) that already validated
    /// this immutable plan against `table_row_limits` at model load time. Retains every per-step
    /// lane, batch-layout, vocabulary, history-length, and table-row-limit check.
    pub(crate) fn plan_step_prevalidated(
        &self,
        cursors: &[EngramContextCursor],
        long_histories: Option<&[Vec<u32>]>,
        batch: &[BatchTokenPos],
        seq_len: usize,
        table_row_limits: &BTreeMap<u16, usize>,
    ) -> core::result::Result<StagedStepPlan, AddressingError> {
        let batch_size = cursors.len();
        if batch_size == 0
            || seq_len == 0
            || batch_size.checked_mul(seq_len) != Some(batch.len())
        {
            return Err(AddressingError::InvalidConfig(
                "plan_step requires positive batch_size, seq_len, and batch.len() == batch_size * seq_len".into(),
            ));
        }
        if let Some(lh) = long_histories
            && lh.len() != batch_size
        {
            return Err(AddressingError::InvalidConfig(format!(
                "plan_step long_histories lane count {} != batch_size {batch_size}",
                lh.len()
            )));
        }
        for b in 0..batch_size {
            for p in 0..seq_len {
                let item = batch[b * seq_len + p];
                if item.lane != b || item.pos != p {
                    return Err(AddressingError::InvalidConfig(format!(
                        "plan_step expects batch-major (lane={b}, pos={p}), got ({}, {})",
                        item.lane, item.pos
                    )));
                }
            }
        }
        match self {
            Self::Qwen4(plan) => plan_qwen4_step(plan, cursors, batch, seq_len, table_row_limits),
            Self::DeepSeek41(plan) => {
                plan_deepseek41_step(plan, cursors, long_histories, batch, seq_len, table_row_limits)
            }
        }
    }

    /// Atomically publish a staged step transition once all layer gathers and execution succeed.
    pub fn commit_step(
        cursors: &mut [EngramContextCursor],
        long_histories: Option<&mut [Vec<u32>]>,
        staged: &StagedStepPlan,
    ) -> core::result::Result<(), AddressingError> {
        if cursors.len() != staged.next_cursors.len() {
            return Err(AddressingError::InvalidConfig("commit_step cursor lane count mismatch".into()));
        }
        match (long_histories, staged.next_long_histories.as_ref()) {
            (Some(lh), Some(next_lh)) => {
                if lh.len() != next_lh.len() || lh.len() != cursors.len() {
                    return Err(AddressingError::InvalidConfig(
                        "commit_step long_histories lane count mismatch".into(),
                    ));
                }
                for (dst, src) in lh.iter_mut().zip(next_lh.iter()) {
                    dst.clone_from(src);
                }
            }
            (None, None) => {}
            (Some(_), None) => {
                return Err(AddressingError::InvalidConfig(
                    "commit_step missing staged long_histories".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(AddressingError::InvalidConfig(
                    "commit_step requires long_histories matching staged plan".into(),
                ));
            }
        }
        cursors.copy_from_slice(&staged.next_cursors);
        Ok(())
    }
}

fn plan_qwen4_step(
    plan: &Qwen4PlePlan,
    cursors: &[EngramContextCursor],
    batch: &[BatchTokenPos],
    seq_len: usize,
    table_row_limits: &BTreeMap<u16, usize>,
) -> core::result::Result<StagedStepPlan, AddressingError> {
    let &rows_limit = table_row_limits
        .get(&plan.table_id)
        .ok_or(AddressingError::UnknownTable { table_id: plan.table_id })?;
    let cfg = &plan.config;
    let nh = cfg.n_heads();
    let max_prev = cfg.ngram_size - 1;
    let batch_size = cursors.len();
    let mut next_cursors = cursors.to_vec();
    let req_cap = batch
        .len()
        .checked_mul(nh)
        .ok_or_else(|| AddressingError::InvalidConfig("Qwen4PlePlan request count overflow".into()))?;
    let mut reqs = Vec::with_capacity(req_cap);

    for b in 0..batch_size {
        let mut lane_cursor = cursors[b];
        for p in 0..seq_len {
            let item = batch[b * seq_len + p];
            if item.kind == TokenStepKind::InactiveBatchPad {
                reqs.extend(core::iter::repeat_n((plan.table_id, None), nh));
                continue;
            }
            if (item.token as usize) >= plan.vocab_size {
                return Err(AddressingError::TokenOutOfVocab {
                    token: item.token,
                    vocab_size: plan.vocab_size,
                });
            }
            let prev = lane_cursor.prev_tokens(max_prev);
            let row_ids = reference::qwen4::ple_ngram_rows(
                prev,
                &[item.token],
                1,
                cfg.ngram_size,
                cfg.heads_per_ngram,
                cfg.eos_token_id,
                &cfg.layer_multipliers,
                &cfg.head_offsets,
                &cfg.head_vocab_sizes,
            );
            for r in row_ids {
                if r >= rows_limit {
                    return Err(AddressingError::RowOutOfRange { row: r as u64, rows: rows_limit });
                }
                reqs.push((plan.table_id, Some(r as u64)));
            }
            lane_cursor.advance_one(item.token);
        }
        next_cursors[b] = lane_cursor;
    }

    Ok(StagedStepPlan {
        layer_requests: vec![reqs],
        next_cursors,
        next_long_histories: None,
    })
}

pub(super) fn plan_deepseek41_step(
    plan: &DeepSeekEngramPlan,
    cursors: &[EngramContextCursor],
    long_histories: Option<&[Vec<u32>]>,
    batch: &[BatchTokenPos],
    seq_len: usize,
    table_row_limits: &BTreeMap<u16, usize>,
) -> core::result::Result<StagedStepPlan, AddressingError> {
    let keep = plan.ngram_size - 1;
    let nh = plan.heads_per_token();
    let batch_size = cursors.len();
    if let Some(lh) = long_histories
        && lh.len() != batch_size
    {
        return Err(AddressingError::InvalidConfig(format!(
            "DeepSeekEngramPlan long_histories lane count {} != batch_size {batch_size}",
            lh.len()
        )));
    }
    if plan.needs_long_history() && long_histories.is_none() {
        return Err(AddressingError::InvalidConfig(format!(
            "DeepSeekEngramPlan ngram_size {} > {} requires explicit long_histories per lane",
            plan.ngram_size,
            MAX_ENGRAM_HISTORY + 1
        )));
    }

    let req_cap = batch
        .len()
        .checked_mul(nh)
        .ok_or_else(|| AddressingError::InvalidConfig("DeepSeekEngramPlan request count overflow".into()))?;
    let mut next_cursors = cursors.to_vec();
    let mut next_long = long_histories.map(|lh| lh.to_vec());
    let mut layer_requests: Vec<Vec<(u16, Option<u64>)>> = plan
        .layers
        .iter()
        .map(|_| Vec::with_capacity(req_cap))
        .collect();

    for b in 0..batch_size {
        let lane_items = &batch[b * seq_len..(b + 1) * seq_len];
        let mut active_tokens: Vec<u32> = Vec::with_capacity(seq_len);
        let init_hist: Vec<u32> = match long_histories {
            Some(lh) => lh[b].clone(),
            None => cursors[b].prev_tokens(keep).to_vec(),
        };

        for item in lane_items {
            if item.kind == TokenStepKind::InactiveBatchPad {
                for (li, layer) in plan.layers.iter().enumerate() {
                    layer_requests[li].extend(core::iter::repeat_n((layer.table_id, None), nh));
                }
                continue;
            }
            let raw_cid = plan
                .token_map
                .get(item.token as usize)
                .copied()
                .ok_or(AddressingError::TokenOutOfVocab {
                    token: item.token,
                    vocab_size: plan.token_map.len(),
                })?;
            let pos = active_tokens.len();
            active_tokens.push(item.token);

            if plan.zero_gate_engram_mask && (item.kind == TokenStepKind::DeadBarrier || raw_cid < 0) {
                for (li, layer) in plan.layers.iter().enumerate() {
                    layer_requests[li].extend(core::iter::repeat_n((layer.table_id, None), nh));
                }
                continue;
            }

            for (li, layer) in plan.layers.iter().enumerate() {
                let &rows_limit = table_row_limits
                    .get(&layer.table_id)
                    .ok_or(AddressingError::UnknownTable { table_id: layer.table_id })?;
                let mut blocked = false;
                let mut rolling = 0_u64;
                for (lag, &mult) in layer.multipliers.iter().enumerate() {
                    let tok_opt = if let Some(i) = pos.checked_sub(lag) {
                        active_tokens.get(i).copied()
                    } else {
                        init_hist
                            .len()
                            .checked_sub(lag - pos)
                            .and_then(|i| init_hist.get(i).copied())
                    };
                    let compressed = tok_opt
                        .and_then(|t| plan.token_map.get(t as usize).copied())
                        .unwrap_or(-1);
                    blocked |= compressed < 0 || (lag == 0 && item.kind == TokenStepKind::DeadBarrier);
                    let code = if blocked { plan.compressed_pad } else { compressed as u64 };
                    rolling ^= code.wrapping_mul(mult);
                    if lag > 0 {
                        let start = (lag - 1) * plan.heads_per_ngram;
                        for g in 0..plan.heads_per_ngram {
                            let h = start + g;
                            let off = layer.head_offsets[h];
                            let prime = layer.head_vocab_sizes[h];
                            let row = off
                                .checked_add(rolling % prime)
                                .ok_or(AddressingError::RowOutOfRange {
                                    row: u64::MAX,
                                    rows: rows_limit,
                                })?;
                            if row >= rows_limit as u64 {
                                return Err(AddressingError::RowOutOfRange { row, rows: rows_limit });
                            }
                            layer_requests[li].push((layer.table_id, Some(row)));
                        }
                    }
                }
            }
        }

        next_cursors[b].advance(&active_tokens);
        if let Some(ref mut lh_vec) = next_long {
            let hist = &mut lh_vec[b];
            let add = keep.min(active_tokens.len());
            let retain_start = hist.len().saturating_sub(keep - add);
            hist.drain(..retain_start);
            hist.extend_from_slice(&active_tokens[active_tokens.len() - add..]);
        }
    }

    Ok(StagedStepPlan {
        layer_requests,
        next_cursors,
        next_long_histories: next_long,
    })
}
