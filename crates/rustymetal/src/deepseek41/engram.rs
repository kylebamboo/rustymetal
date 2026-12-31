use crate::moe::sigmoid;
use crate::nn::Linear;
use crate::ple::{
    BatchTokenPos, DeepSeekEngramLayerPlan, DeepSeekEngramPlan, EngramContextCursor,
    NgramIndexPlan, PleTable, StagedStepPlan, TokenStepKind,
};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, MatmulImpl, Result};
use reference::ops::{div, sqrt};
use std::collections::BTreeMap;

use super::hc::unit_norm;

pub(crate) struct Engram {
    pub table: PleTable,
    pub map: Vec<i32>,
    pub pad: u64,
    pub ngram: usize,
    pub heads: usize,
    pub layers: Vec<EngramHash>,
}

pub(crate) struct EngramHash {
    pub multipliers: Vec<u64>,
    pub buckets: Vec<(u64, u64)>,
}

#[derive(Clone)]
pub(crate) struct EngramWeights {
    pub kv: Linear,
    pub gate: Array,
}

impl Engram {
    fn ids(&self, module: usize, prev: &[u32], tokens: &[u32]) -> Result<Vec<usize>> {
        let hash = &self.layers[module];
        let mut rows = Vec::with_capacity(tokens.len() * hash.buckets.len());
        for (pos, _) in tokens.iter().enumerate() {
            let mut blocked = false;
            let mut rolling = 0u64;
            for (lag, &mult) in hash.multipliers.iter().enumerate() {
                let id = if let Some(i) = pos.checked_sub(lag) {
                    tokens.get(i)
                } else {
                    prev.len().checked_sub(lag - pos).and_then(|i| prev.get(i))
                };
                let compressed = id.and_then(|id| self.map.get(*id as usize)).copied().unwrap_or(-1);
                blocked |= compressed < 0;
                let code = if blocked { self.pad } else { compressed as u64 };
                rolling ^= code.wrapping_mul(mult);
                if lag > 0 {
                    let start = (lag - 1) * self.heads;
                    for &(offset, prime) in &hash.buckets[start..start + self.heads] {
                        let row = offset
                            .checked_add(rolling % prime)
                            .and_then(|i| usize::try_from(i).ok())
                            .ok_or_else(|| Error::Format("deepseek41: engram row overflow".into()))?;
                        rows.push(row);
                    }
                }
            }
        }
        Ok(rows)
    }

    pub(super) fn to_index_plan(&self) -> Result<NgramIndexPlan> {
        let compressed_vocab_size = self
            .map
            .iter()
            .copied()
            .filter(|&v| v >= 0)
            .max()
            .and_then(|m| u32::try_from(m).ok()?.checked_add(1))
            .unwrap_or((self.pad as u32).saturating_add(1));
        let pad_token_id = self
            .map
            .iter()
            .position(|&v| v >= 0 && v as u64 == self.pad)
            .ok_or_else(|| Error::Format("deepseek41: engram pad token missing from map".into()))?;
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(li, h)| DeepSeekEngramLayerPlan {
                layer_id: li,
                table_id: 0,
                multipliers: h.multipliers.clone(),
                head_offsets: h.buckets.iter().map(|&(o, _)| o).collect(),
                head_vocab_sizes: h.buckets.iter().map(|&(_, p)| p).collect(),
            })
            .collect();
        Ok(NgramIndexPlan::DeepSeek41(DeepSeekEngramPlan {
            ngram_size: self.ngram,
            heads_per_ngram: self.heads,
            compressed_vocab_size,
            token_map: self.map.clone(),
            pad_token_id,
            compressed_pad: self.pad,
            layers,
            zero_gate_engram_mask: false,
        }))
    }

    pub(super) fn plan_all_layers(&self, prev: &[u32], tokens: &[u32]) -> Result<StagedStepPlan> {
        let plan = self.to_index_plan()?;
        let limits = BTreeMap::from([(0u16, self.table.rows())]);
        let mut cursor = EngramContextCursor::new();
        cursor.advance(prev);
        let long_hist = [prev.to_vec()];
        let batch: Vec<BatchTokenPos> = tokens
            .iter()
            .enumerate()
            .map(|(pos, &tok)| {
                let kind = match self.map.get(tok as usize).copied() {
                    Some(v) if v < 0 => TokenStepKind::DeadBarrier,
                    _ => TokenStepKind::Normal,
                };
                BatchTokenPos { lane: 0, pos, token: tok, kind }
            })
            .collect();
        let staged = plan.plan_step(&[cursor], Some(&long_hist), &batch, tokens.len(), &limits)?;
        Ok(staged)
    }

    pub(super) fn gather_planned(&self, module: usize, staged: &StagedStepPlan, tokens_len: usize, x: &Array) -> Result<Array> {
        let reqs = staged
            .layer_requests
            .get(module)
            .ok_or_else(|| Error::Internal(format!("deepseek41: missing planned engram layer {module}")))?;
        let opts: Vec<Option<u64>> = reqs.iter().map(|&(_, opt)| opt).collect();
        self.table
            .gather_rows_opt(&opts, x.dtype(), x.device())?
            .try_reshape(&[
                1,
                tokens_len,
                self.layers[module].buckets.len() * self.table.cols(),
            ])
    }

    pub(super) fn commit_planned(&self, history: &mut Vec<u32>, staged: &StagedStepPlan) -> Result<()> {
        let mut dummy = [EngramContextCursor::new()];
        let mut lh = [core::mem::take(history)];
        let res = NgramIndexPlan::commit_step(&mut dummy, Some(&mut lh), staged);
        *history = core::mem::take(&mut lh[0]);
        res.map_err(Into::into)
    }

    #[allow(dead_code)]
    pub(super) fn gather(&self, module: usize, prev: &[u32], tokens: &[u32], x: &Array) -> Result<Array> {
        let ids = self.ids(module, prev, tokens)?;
        self.table.gather_rows(&ids, x.dtype(), x.device())?.try_reshape(&[
            1,
            tokens.len(),
            self.layers[module].buckets.len() * self.table.cols(),
        ])
    }

    #[allow(dead_code)]
    pub(super) fn update_history(&self, history: &mut Vec<u32>, tokens: &[u32]) {
        let keep = self.ngram - 1;
        let add = keep.min(tokens.len());
        let retain_start = history.len().saturating_sub(keep - add);
        history.drain(..retain_start);
        history.extend_from_slice(&tokens[tokens.len() - add..]);
    }
}

impl EngramWeights {
    pub(super) fn apply(&self, x: &Array, rows: &Array, eps: f32, mm: MatmulImpl) -> Result<Array> {
        let (t, hc, d) = (x.shape()[1], x.shape()[2], x.shape()[3]);
        let kv = self.kv.forward_with(rows, mm)?.try_reshape(&[1, t, hc + 1, d])?;
        let key = kv.try_slice(2, 0, hc)?;
        let value = kv.try_slice(2, hc, hc + 1)?;
        let a = unit_norm(&x.try_astype(Dtype::F32)?, eps, d)?;
        let k = unit_norm(&key.try_astype(Dtype::F32)?, eps, d)?;
        let scale = Array::scalar(div(1.0, sqrt(d as f32)), x.device())?;
        let dot = a
            .try_binary(&k, BinaryOp::Mul)?
            .try_binary(&self.gate, BinaryOp::Mul)?
            .try_sum_axes(&[-1], true)?
            .try_binary(&scale, BinaryOp::Mul)?;
        let sign = Array::try_where(
            &dot.try_compare(&Array::scalar(0.0, x.device())?, CompareOp::Lt)?,
            &Array::scalar(-1.0, x.device())?,
            &Array::scalar(1.0, x.device())?,
        )?;
        let mag = dot
            .try_abs()?
            .try_maximum(&Array::scalar(1e-6, x.device())?)?
            .try_sqrt()?;
        let gate = sigmoid(&mag.try_binary(&sign, BinaryOp::Mul)?, Dtype::F32)?;
        let delta = value
            .try_astype(Dtype::F32)?
            .try_binary(&gate, BinaryOp::Mul)?
            .try_astype(x.dtype())?;
        x.try_binary(&delta, BinaryOp::Add)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use reference::math::exp_f32;
    use reference::ops::{add, mul};

    #[test]
    fn deepseek41_engram_pad_latches_after_dead_token_and_sign_zero_is_positive() -> Result<()> {
        let engram = Engram {
            table: PleTable::from_f32(vec![0.0; 34], 17, 2)?,
            map: vec![3, 5, -1, 7],
            pad: 3,
            ngram: 3,
            heads: 1,
            layers: vec![EngramHash {
                multipliers: vec![11, 13, 17],
                buckets: vec![(0, 7), (7, 10)],
            }],
        };
        let hash = |cur: u64, lag1: u64, lag2: u64| {
            let partial = (cur * 11) ^ (lag1 * 13);
            [(partial % 7) as usize, ((partial ^ (lag2 * 17)) % 10 + 7) as usize]
        };
        assert_eq!(
            engram.ids(0, &[3, 2], &[1, 2, 3])?,
            [hash(5, 3, 3), hash(3, 3, 3), hash(7, 3, 3)].concat()
        );
        assert_eq!(engram.ids(0, &[3], &[1])?, hash(5, 7, 3));

        let exp = div(1.0, add(1.0, exp_f32(-sqrt(1e-6))));
        for dev in [Device::Cpu, Device::Gpu] {
            let kv = Linear::Dense {
                w: Array::from_slice(&[0.0, 0.0, 1.0, 2.0], &[4, 1], dev)?,
                bias: None,
            };
            let gate = Array::from_slice(&[0.0; 2], &[1, 2], dev)?;
            let x = Array::from_slice(&[2.0, 4.0], &[1, 1, 1, 2], dev)?;
            let rows = Array::from_slice(&[1.0], &[1, 1, 1], dev)?;
            let out = EngramWeights { kv, gate }.apply(&x, &rows, 1e-5, MatmulImpl::Exact)?;
            assert_eq!(
                out.to_bits()?,
                [add(2.0, exp).to_bits(), add(4.0, mul(2.0, exp)).to_bits()]
            );
        }
        Ok(())
    }
}
