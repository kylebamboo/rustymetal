//! Deterministic `T0` PLE and multi-head hashed N-gram (`Engram`) row addressing:
//! 36-byte `Copy` [`EngramContextCursor`] with $O(1)$ MTP/DSpark rollback, 1-gram PLE,
//! compressed-vocab [`HashedNgramConfig`], [`AddressingScheme::DeepSeek41Engram`], and unified
//! [`NgramIndexPlan`] re-exports.

#![deny(unsafe_code)]

pub use super::ngram_plan::{
    BatchTokenPos, DeepSeekEngramLayerPlan, DeepSeekEngramPlan, NgramIndexPlan, Qwen4PlePlan,
    StagedStepPlan, TokenStepKind,
};

use super::ngram_plan::plan_deepseek41_step;
use crate::qwen4::PleConfig;
use crate::Error;
use reference::ngram::is_prime_u64;
use std::collections::BTreeMap;

pub const MAX_ENGRAM_HISTORY: usize = 8;

/// Fixed 36-byte `Copy` token-history cursor for chunked prefill and $O(1)$ MTP/DSpark rollback.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct EngramContextCursor {
    hist: [u32; MAX_ENGRAM_HISTORY],
    len: u32,
}
const _: () = assert!(core::mem::size_of::<EngramContextCursor>() == 36);

impl EngramContextCursor {
    pub const fn new() -> Self {
        Self { hist: [0; MAX_ENGRAM_HISTORY], len: 0 }
    }
    pub fn reset(&mut self) {
        *self = Self::new();
    }
    pub fn len(&self) -> usize {
        (self.len as usize).min(MAX_ENGRAM_HISTORY)
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn prev_tokens(&self, max_prev: usize) -> &[u32] {
        let n = self.len();
        &self.hist[n - n.min(max_prev)..n]
    }
    pub fn advance(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            let n = self.len();
            if n < MAX_ENGRAM_HISTORY {
                self.hist[n] = tok;
                self.len = (n + 1) as u32;
            } else {
                self.hist.copy_within(1..MAX_ENGRAM_HISTORY, 0);
                self.hist[MAX_ENGRAM_HISTORY - 1] = tok;
            }
        }
    }
    pub fn advance_one(&mut self, tok: u32) {
        self.advance(&[tok]);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashedNgramConfig {
    pub table_id: u16,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub compressed_vocab_size: u32,
    pub compression_map: Vec<u32>,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AddressingScheme {
    Direct1Gram { table_id: u16, vocab_size: usize },
    HashedNgram(HashedNgramConfig),
    Qwen4Native(PleConfig),
    DeepSeek41Engram(DeepSeekEngramPlan),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AddressingError {
    UnknownTable { table_id: u16 },
    InvalidConfig(String),
    EvenMultiplier { index: usize, value: u64 },
    NonPrimeHeadModulus { head: usize, modulus: u64 },
    OverlappingHeadRanges { head_a: usize, head_b: usize },
    TokenOutOfVocab { token: u32, vocab_size: usize },
    RowOutOfRange { row: u64, rows: usize },
}

impl core::fmt::Display for AddressingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownTable { table_id } => {
                write!(f, "offload: unknown engram/PLE table_id {table_id}")
            }
            Self::InvalidConfig(m) => write!(f, "offload: invalid addressing config: {m}"),
            Self::EvenMultiplier { index, value } => {
                write!(f, "offload: engram multiplier[{index}] = {value:#x} must be odd")
            }
            Self::NonPrimeHeadModulus { head, modulus } => {
                write!(f, "offload: engram head {head} vocab modulus {modulus} is not prime")
            }
            Self::OverlappingHeadRanges { head_a, head_b } => {
                write!(f, "offload: engram head ranges {head_a} and {head_b} overlap")
            }
            Self::TokenOutOfVocab { token, vocab_size } => {
                write!(f, "offload: engram token {token} out of vocabulary range {vocab_size}")
            }
            Self::RowOutOfRange { row, rows } => {
                write!(f, "offload: engram row {row} out of table range {rows}")
            }
        }
    }
}

impl From<AddressingError> for Error {
    fn from(e: AddressingError) -> Self {
        match e {
            AddressingError::TokenOutOfVocab { .. } | AddressingError::UnknownTable { .. } => {
                Error::InvalidArgument(e.to_string())
            }
            _ => Error::Format(e.to_string()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PleAddressResolver {
    scheme: AddressingScheme,
    table_rows: usize,
    heads_per_token: usize,
    table_row_limits: BTreeMap<u16, usize>,
}

impl PleAddressResolver {
    pub fn new_validated(
        scheme: AddressingScheme,
        table_row_limits: &BTreeMap<u16, usize>,
    ) -> core::result::Result<Self, AddressingError> {
        let limits = table_row_limits.clone();
        match &scheme {
            AddressingScheme::Direct1Gram { table_id, vocab_size } => {
                let &rows = limits
                    .get(table_id)
                    .ok_or(AddressingError::UnknownTable { table_id: *table_id })?;
                if *vocab_size == 0 || *vocab_size > rows {
                    return Err(AddressingError::InvalidConfig("1-gram vocab_size out of range".into()));
                }
                Ok(Self { scheme, table_rows: rows, heads_per_token: 1, table_row_limits: limits })
            }
            AddressingScheme::Qwen4Native(cfg) => {
                let &rows = limits.get(&0).ok_or(AddressingError::UnknownTable { table_id: 0 })?;
                if cfg.ngram_size > MAX_ENGRAM_HISTORY + 1 {
                    return Err(AddressingError::InvalidConfig("ngram_size > 9".into()));
                }
                let nh = cfg
                    .validate(rows)
                    .map_err(|e| AddressingError::InvalidConfig(e.to_string()))?;
                Ok(Self { scheme, table_rows: rows, heads_per_token: nh, table_row_limits: limits })
            }
            AddressingScheme::DeepSeek41Engram(plan) => {
                if plan.layers.len() != 1 {
                    return Err(AddressingError::InvalidConfig(format!(
                        "PleAddressResolver DeepSeek41Engram requires exactly 1 layer (got {}); use NgramIndexPlan::plan_step for multi-layer plans",
                        plan.layers.len()
                    )));
                }
                plan.validate(&limits)?;
                let rows = limits.get(&plan.layers[0].table_id).copied().unwrap_or(0);
                let nh = plan.heads_per_token();
                Ok(Self { scheme, table_rows: rows, heads_per_token: nh, table_row_limits: limits })
            }
            AddressingScheme::HashedNgram(c) => {
                let &rows = limits
                    .get(&c.table_id)
                    .ok_or(AddressingError::UnknownTable { table_id: c.table_id })?;
                if !(2..=MAX_ENGRAM_HISTORY + 1).contains(&c.ngram_size)
                    || c.heads_per_ngram == 0
                    || c.compressed_vocab_size == 0
                    || c.compression_map.is_empty()
                {
                    return Err(AddressingError::InvalidConfig("HashedNgram invalid dimensions".into()));
                }
                let nh = (c.ngram_size - 1)
                    .checked_mul(c.heads_per_ngram)
                    .ok_or_else(|| AddressingError::InvalidConfig("n_heads overflow".into()))?;
                if c.multipliers.len() < c.ngram_size
                    || c.head_offsets.len() != nh
                    || c.head_vocab_sizes.len() != nh
                {
                    return Err(AddressingError::InvalidConfig("HashedNgram slice lengths mismatch".into()));
                }
                for (idx, &m) in c.multipliers[..c.ngram_size].iter().enumerate() {
                    if m & 1 == 0 {
                        return Err(AddressingError::EvenMultiplier { index: idx, value: m });
                    }
                }
                if c.compression_map.iter().any(|&v| v != u32::MAX && v >= c.compressed_vocab_size) {
                    return Err(AddressingError::InvalidConfig("vocab_map entry out of compressed range".into()));
                }
                let mut spans = Vec::with_capacity(nh);
                for h in 0..nh {
                    let (off, vs) = (c.head_offsets[h], c.head_vocab_sizes[h]);
                    let end = off
                        .checked_add(vs)
                        .filter(|&e| vs >= 2 && e <= i32::MAX as u64 && e <= rows as u64)
                        .ok_or_else(|| {
                            if vs < 2 {
                                AddressingError::NonPrimeHeadModulus { head: h, modulus: vs }
                            } else {
                                AddressingError::InvalidConfig("head range exceeds table rows".into())
                            }
                        })?;
                    if !is_prime_u64(vs) {
                        return Err(AddressingError::NonPrimeHeadModulus { head: h, modulus: vs });
                    }
                    spans.push((off, end, h));
                }
                spans.sort_unstable_by_key(|s| s.0);
                for w in spans.windows(2) {
                    if w[1].0 < w[0].1 {
                        return Err(AddressingError::OverlappingHeadRanges {
                            head_a: w[0].2,
                            head_b: w[1].2,
                        });
                    }
                }
                Ok(Self { scheme, table_rows: rows, heads_per_token: nh, table_row_limits: limits })
            }
        }
    }

    pub const fn heads_per_token(&self) -> usize {
        self.heads_per_token
    }

    pub fn resolve_cursor(
        &self,
        cursor: &mut EngramContextCursor,
        tokens: &[u32],
        batch_size: usize,
    ) -> core::result::Result<Vec<(u16, Option<u64>)>, AddressingError> {
        if let AddressingScheme::DeepSeek41Engram(p) = &self.scheme
            && p.needs_long_history()
        {
            return Err(AddressingError::InvalidConfig(format!(
                "PleAddressResolver::resolve_cursor cannot serve DeepSeek41Engram with ngram_size {} > {}; use NgramIndexPlan::plan_step/commit_step with explicit long_histories",
                p.ngram_size,
                MAX_ENGRAM_HISTORY + 1
            )));
        }
        let max_prev = match &self.scheme {
            AddressingScheme::Direct1Gram { .. } => 0,
            AddressingScheme::Qwen4Native(c) => c.ngram_size - 1,
            AddressingScheme::HashedNgram(c) => c.ngram_size - 1,
            AddressingScheme::DeepSeek41Engram(p) => p.ngram_size - 1,
        };
        let prev = if batch_size == 1 { cursor.prev_tokens(max_prev) } else { &[] };
        let out = self.resolve_with_prev(prev, tokens, batch_size)?;
        if batch_size == 1 {
            cursor.advance(tokens);
        }
        Ok(out)
    }

    pub fn resolve_with_prev(
        &self,
        prev: &[u32],
        tokens: &[u32],
        batch_size: usize,
    ) -> core::result::Result<Vec<(u16, Option<u64>)>, AddressingError> {
        if batch_size == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(batch_size) {
            return Err(AddressingError::InvalidConfig(
                "tokens must be positive and divisible by batch_size".into(),
            ));
        }
        match &self.scheme {
            AddressingScheme::Direct1Gram { table_id, vocab_size } => Ok(tokens
                .iter()
                .map(|&t| (*table_id, ((t as usize) < *vocab_size).then_some(u64::from(t))))
                .collect()),
            AddressingScheme::Qwen4Native(cfg) => {
                let rows = reference::qwen4::ple_ngram_rows(
                    prev,
                    tokens,
                    batch_size,
                    cfg.ngram_size,
                    cfg.heads_per_ngram,
                    cfg.eos_token_id,
                    &cfg.layer_multipliers,
                    &cfg.head_offsets,
                    &cfg.head_vocab_sizes,
                );
                if let Some(&bad) = rows.iter().find(|&&r| r >= self.table_rows) {
                    return Err(AddressingError::RowOutOfRange {
                        row: bad as u64,
                        rows: self.table_rows,
                    });
                }
                Ok(rows.into_iter().map(|r| (0u16, Some(r as u64))).collect())
            }
            AddressingScheme::HashedNgram(c) => {
                resolve_hashed_ngram(c, self.table_rows, self.heads_per_token, prev, tokens, batch_size)
            }
            AddressingScheme::DeepSeek41Engram(plan) => {
                if plan.layers.len() != 1 {
                    return Err(AddressingError::InvalidConfig(format!(
                        "PleAddressResolver DeepSeek41Engram requires exactly 1 layer (got {}); use NgramIndexPlan::plan_step for multi-layer plans",
                        plan.layers.len()
                    )));
                }
                let seq_len = tokens.len() / batch_size;
                let mut cursors = vec![EngramContextCursor::new(); batch_size];
                if batch_size == 1 {
                    cursors[0].advance(prev);
                }
                let long_vec: Option<Vec<Vec<u32>>> = if plan.needs_long_history() {
                    let mut v = vec![Vec::new(); batch_size];
                    if batch_size == 1 {
                        v[0] = prev.to_vec();
                    }
                    Some(v)
                } else {
                    None
                };
                let mut batch_pos = Vec::with_capacity(tokens.len());
                for b in 0..batch_size {
                    for p in 0..seq_len {
                        let tok = tokens[b * seq_len + p];
                        let kind = match plan.token_map.get(tok as usize).copied() {
                            Some(v) if v < 0 => TokenStepKind::DeadBarrier,
                            _ => TokenStepKind::Normal,
                        };
                        batch_pos.push(BatchTokenPos { lane: b, pos: p, token: tok, kind });
                    }
                }
                let staged = plan_deepseek41_step(
                    plan,
                    &cursors,
                    long_vec.as_deref(),
                    &batch_pos,
                    seq_len,
                    &self.table_row_limits,
                )?;
                Ok(staged.layer_requests.into_iter().next().unwrap_or_default())
            }
        }
    }
}

fn resolve_hashed_ngram(
    c: &HashedNgramConfig,
    table_rows: usize,
    nh: usize,
    prev: &[u32],
    tokens: &[u32],
    batch_size: usize,
) -> core::result::Result<Vec<(u16, Option<u64>)>, AddressingError> {
    let seq_len = tokens.len() / batch_size;
    let out_cap = tokens
        .len()
        .checked_mul(nh)
        .ok_or_else(|| AddressingError::InvalidConfig("HashedNgram output length overflow".into()))?;
    let mut out = Vec::with_capacity(out_cap);
    let map_tok = |raw: u32| -> core::result::Result<Option<u64>, AddressingError> {
        let &cid = c
            .compression_map
            .get(raw as usize)
            .ok_or(AddressingError::TokenOutOfVocab {
                token: raw,
                vocab_size: c.compression_map.len(),
            })?;
        Ok((cid != u32::MAX).then_some(u64::from(cid)))
    };
    let (bos_pad, mut ctx) = (Some(u64::from(c.compressed_vocab_size)), [None; MAX_ENGRAM_HISTORY + 1]);
    for b in 0..batch_size {
        let (seq, hist) = (&tokens[b * seq_len..(b + 1) * seq_len], if batch_size == 1 { prev } else { &[] });
        for i in 0..seq_len {
            ctx[0] = map_tok(seq[i])?;
            for (s, slot) in ctx.iter_mut().enumerate().take(c.ngram_size).skip(1) {
                let total_pos = hist.len() + i;
                *slot = if total_pos >= s {
                    let idx = total_pos - s;
                    map_tok(if idx < hist.len() { hist[idx] } else { seq[idx - hist.len()] })?
                } else {
                    bos_pad
                };
            }
            for n in 2..=c.ngram_size {
                if ctx[..n].iter().any(Option::is_none) {
                    out.extend(core::iter::repeat_n((c.table_id, None), c.heads_per_ngram));
                    continue;
                }
                let mixed = (0..n).fold(0u64, |acc, j| {
                    acc ^ ctx[j].unwrap_or(0).wrapping_mul(c.multipliers[j])
                });
                for g in 0..c.heads_per_ngram {
                    let h = (n - 2) * c.heads_per_ngram + g;
                    let row = (mixed % c.head_vocab_sizes[h]).wrapping_add(c.head_offsets[h]);
                    if row >= table_rows as u64 {
                        return Err(AddressingError::RowOutOfRange { row, rows: table_rows });
                    }
                    out.push((c.table_id, Some(row)));
                }
            }
        }
    }
    Ok(out)
}
