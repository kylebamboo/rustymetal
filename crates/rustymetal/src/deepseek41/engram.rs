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
    plan: NgramIndexPlan,
    table_row_limits: BTreeMap<u16, usize>,
    heads_per_token: usize,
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
    pub(crate) fn new(
        table: PleTable,
        map: Vec<i32>,
        pad_token_id: usize,
        pad: u64,
        ngram: usize,
        heads: usize,
        layers: Vec<EngramHash>,
    ) -> Result<Self> {
        let compressed_vocab_size = map
            .iter()
            .copied()
            .filter(|&v| v >= 0)
            .max()
            .and_then(|m| u32::try_from(m).ok()?.checked_add(1))
            .unwrap_or((pad as u32).saturating_add(1));
        let layer_plans = layers
            .into_iter()
            .enumerate()
            .map(|(li, h)| DeepSeekEngramLayerPlan {
                layer_id: li,
                table_id: 0,
                multipliers: h.multipliers,
                head_offsets: h.buckets.iter().map(|&(o, _)| o).collect(),
                head_vocab_sizes: h.buckets.iter().map(|&(_, p)| p).collect(),
            })
            .collect();
        let ds_plan = DeepSeekEngramPlan {
            ngram_size: ngram,
            heads_per_ngram: heads,
            compressed_vocab_size,
            token_map: map,
            pad_token_id,
            compressed_pad: pad,
            layers: layer_plans,
            zero_gate_engram_mask: false,
        };
        let heads_per_token = ds_plan.heads_per_token();
        let plan = NgramIndexPlan::DeepSeek41(ds_plan);
        let table_row_limits = BTreeMap::from([(0u16, table.rows())]);
        plan.validate(&table_row_limits)?;
        Ok(Self { table, plan, table_row_limits, heads_per_token })
    }

    fn token_map(&self) -> &[i32] {
        match &self.plan {
            NgramIndexPlan::DeepSeek41(p) => &p.token_map,
            NgramIndexPlan::Qwen4(_) => &[],
        }
    }

    #[cfg(test)]
    fn ids(&self, module: usize, prev: &[u32], tokens: &[u32]) -> Result<Vec<usize>> {
        let staged = self.plan_all_layers(prev, tokens)?;
        let reqs = staged
            .layer_requests
            .get(module)
            .ok_or_else(|| Error::Internal(format!("deepseek41: missing planned engram layer {module}")))?;
        reqs.iter()
            .map(|&(_, opt)| {
                opt.and_then(|r| usize::try_from(r).ok())
                    .ok_or_else(|| Error::Format("deepseek41: engram row overflow".into()))
            })
            .collect()
    }

    pub(super) fn plan_all_layers(&self, prev: &[u32], tokens: &[u32]) -> Result<StagedStepPlan> {
        let map = self.token_map();
        let mut cursor = EngramContextCursor::new();
        cursor.advance(prev);
        let long_hist = [prev.to_vec()];
        let batch: Vec<BatchTokenPos> = tokens
            .iter()
            .enumerate()
            .map(|(pos, &tok)| {
                let kind = match map.get(tok as usize).copied() {
                    Some(v) if v < 0 => TokenStepKind::DeadBarrier,
                    _ => TokenStepKind::Normal,
                };
                BatchTokenPos { lane: 0, pos, token: tok, kind }
            })
            .collect();
        let rows = self.table.rows();
        let staged = if self.table_row_limits.get(&0).copied() == Some(rows) {
            self.plan.plan_step_prevalidated(
                &[cursor],
                Some(&long_hist),
                &batch,
                tokens.len(),
                &self.table_row_limits,
            )?
        } else {
            let limits = BTreeMap::from([(0u16, rows)]);
            self.plan.plan_step_prevalidated(
                &[cursor],
                Some(&long_hist),
                &batch,
                tokens.len(),
                &limits,
            )?
        };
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
                self.heads_per_token * self.table.cols(),
            ])
    }

    pub(super) fn commit_planned(&self, history: &mut Vec<u32>, staged: &StagedStepPlan) -> Result<()> {
        let mut dummy = [EngramContextCursor::new()];
        let mut lh = [core::mem::take(history)];
        let res = NgramIndexPlan::commit_step(&mut dummy, Some(&mut lh), staged);
        *history = core::mem::take(&mut lh[0]);
        res.map_err(Into::into)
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
        let engram = Engram::new(
            PleTable::from_f32(vec![0.0; 34], 17, 2)?,
            vec![3, 5, -1, 7],
            0,
            3,
            3,
            1,
            vec![EngramHash {
                multipliers: vec![11, 13, 17],
                buckets: vec![(0, 7), (7, 10)],
            }],
        )?;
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

    #[test]
    fn deepseek41_engram_warmed_decode_allocations_do_not_scale_with_vocab_size() -> Result<()> {
        let mk_engram = |vocab: usize| -> Result<Engram> {
            let map: Vec<i32> = (0..vocab as i32).map(|i| if i == 2 { -1 } else { i }).collect();
            Engram::new(
                PleTable::from_f32(vec![0.0; 64], 32, 2)?,
                map,
                0,
                0,
                4,
                2,
                vec![
                    EngramHash {
                        multipliers: vec![11, 13, 17, 19],
                        buckets: vec![(0, 5), (5, 5), (10, 5), (15, 5), (20, 5), (25, 7)],
                    },
                    EngramHash {
                        multipliers: vec![23, 29, 31, 37],
                        buckets: vec![(0, 5), (5, 5), (10, 5), (15, 5), (20, 5), (25, 7)],
                    },
                ],
            )
        };
        let e_small = mk_engram(64)?;
        let e_large = mk_engram(131_072)?;
        let prev = [1u32, 3, 4];
        // Warm once, then measure single-token decode planning allocations on 64 vs 131,072 vocab.
        let _ = e_small.plan_all_layers(&prev, &[5])?;
        let _ = e_large.plan_all_layers(&prev, &[5])?;
        let (st_small, alloc_small) =
            metal::test_alloc::requested_bytes(|| e_small.plan_all_layers(&prev, &[5]).unwrap());
        let (st_large, alloc_large) =
            metal::test_alloc::requested_bytes(|| e_large.plan_all_layers(&prev, &[5]).unwrap());
        assert_eq!(st_small.layer_requests, st_large.layer_requests);
        assert_eq!(
            alloc_small, alloc_large,
            "single-token decode planning allocations must not scale with vocab_size"
        );
        assert!(
            alloc_large < 4096,
            "expected O(1) decode planning allocs (< 4 KiB), got {alloc_large} B"
        );
        Ok(())
    }
}
