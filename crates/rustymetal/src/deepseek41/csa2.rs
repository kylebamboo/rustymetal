use crate::kvcache::deepseek41::LayerState;
use crate::nn::{Config, Linear, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use reference::ops::{div, sqrt};

use super::config::{Candidate, Schedule, Topology};

#[derive(Clone)]
pub(crate) struct Attention {
    pub norm: RmsNorm,
    pub qa: Linear,
    pub qa_norm: RmsNorm,
    pub qb: Linear,
    pub kv: Linear,
    pub kv_norm: RmsNorm,
    pub sinks: Array,
    pub out_a: Vec<Linear>,
    pub out_b: Linear,
    pub compressor: Option<Compressor>,
    pub indexer: Option<Indexer>,
}

#[derive(Clone)]
pub(crate) struct Compressor {
    pub value: Linear,
    pub gate: Option<Linear>,
    pub norm: RmsNorm,
    pub index_k: Linear,
    pub index_norm: RmsNorm,
}

#[derive(Clone)]
pub(crate) struct Indexer {
    pub q: Linear,
    pub projection: Linear,
}

fn append(old: Option<&Array>, new: Array) -> Result<Array> {
    match old {
        Some(old) => Array::try_concatenate(&[old, &new], 0),
        None => Ok(new),
    }
}

fn rotate(x: &Array, cos: &Array, sin: &Array, dims: usize) -> Result<Array> {
    let d = x.shape()[x.ndim() - 1];
    if d == dims {
        return x.try_rope(cos, sin, false);
    }
    let start = d - dims;
    let tail = x.try_slice(-1, start, d)?.try_rope(cos, sin, false)?;
    Array::try_concatenate(&[&x.try_slice(-1, 0, start)?, &tail], -1)
}

pub(super) struct Span<'a> {
    pub offset: usize,
    pub tokens: usize,
    pub config: &'a Config,
    pub topology: &'a Topology,
    pub device: crate::Device,
}

impl Span<'_> {
    fn tables(&self, start: usize, count: usize, ratio: usize) -> Result<(Array, Array)> {
        let (base, stride, scaling) = if ratio == 0 {
            (self.config.rope_theta, 1, &crate::rope::Scaling::None)
        } else {
            (self.topology.compressed_base, ratio, &self.topology.compressed_scaling)
        };
        crate::rope::scaled_strided_tables(
            start as u32,
            count,
            stride,
            self.topology.rope_dim,
            base,
            scaling,
            (self.offset + self.tokens) as u64,
            self.device,
        )
    }
}

impl Compressor {
    fn append(&self, cur: &Array, span: &Span<'_>, ratio: usize, store: &mut LayerState) -> Result<()> {
        let mut v = self.value.forward(cur)?;
        let mut s = self.gate.as_ref().map(|gate| gate.forward(cur)).transpose()?;
        if let Some((prev_v, prev_s)) = store.pending.take() {
            v = append(Some(&prev_v), v)?;
            s = s.map(|s| append(Some(&prev_s), s)).transpose()?;
        }
        let rows = v.shape()[0];
        let d = span.config.head_dim;
        let complete = rows / ratio;
        let used = complete * ratio;
        if let Some(ref s) = s
            && used < rows
        {
            store.pending = Some((
                v.try_slice(0, used, rows)?.try_copy()?,
                s.try_slice(0, used, rows)?.try_copy()?,
            ));
        }
        if complete == 0 {
            return Ok(());
        }
        let v = v.try_slice(0, 0, used)?;
        let latent = match s {
            Some(scores) => {
                let scores = scores
                    .try_slice(0, 0, used)?
                    .try_astype(Dtype::F32)?
                    .try_reshape(&[complete, ratio, d])?
                    .try_softmax(1)?;
                v.try_astype(Dtype::F32)?
                    .try_reshape(&[complete, ratio, d])?
                    .try_binary(&scores, BinaryOp::Mul)?
                    .try_sum_axes(&[1], false)?
                    .try_astype(cur.dtype())?
            }
            None => v,
        };
        let comp = self.norm.forward(&latent)?;
        let index = self.index_norm.forward(&self.index_k.forward(&comp)?)?;
        let (cos, sin) = span.tables(span.offset / ratio, complete, ratio)?;
        let n_rope = span.topology.rope_dim;
        store.compressed = Some(append(store.compressed.as_ref(), rotate(&comp, &cos, &sin, n_rope)?)?);
        store.index = Some(append(store.index.as_ref(), rotate(&index, &cos, &sin, n_rope)?)?);
        Ok(())
    }
}

pub(super) type Selections = Vec<Option<Vec<Array>>>;

fn top_k(scores: &Array, k: usize) -> Result<Array> {
    let n = scores.shape()[0];
    let k = k.min(n);
    if n <= crate::moe::MAX_EXPERTS {
        return scores.try_top_k(k);
    }
    let mut ids = scores.try_neg()?.try_argsort(0)?.try_slice(0, 0, k)?.to_bits()?;
    ids.sort_unstable();
    Array::from_indices(&ids, &[k], scores.device())
}

fn candidate_blocks(scores: &Array, cfg: Candidate, n: usize) -> Result<Array> {
    let block = cfg.block.min(n);
    let full = n / block;
    let parts = full * block;
    let max_full = scores
        .try_slice(0, 0, parts)?
        .try_reshape(&[full, block])?
        .try_max_axes(&[-1], false)?;
    let maxima = if parts == n {
        max_full
    } else {
        let tail = scores.try_slice(0, parts, n)?.try_max_axes(&[0], true)?;
        Array::try_concatenate(&[&max_full, &tail], 0)?
    };
    let blocks = maxima.shape()[0];
    let mut pin = vec![0.0f32; blocks];
    pin[blocks - 1] = 1e30;
    let pin = Array::from_slice(&pin, &[blocks], scores.device())?;
    top_k(&maxima.try_binary(&pin, BinaryOp::Add)?, cfg.top_k)
}

fn select(scores: &Array, k: usize, candidates: Option<(&Array, usize)>) -> Result<Array> {
    let n = scores.shape()[0];
    if let Some((blocks, block_size)) = candidates {
        let indices = blocks.to_bits()?;
        let rows: Vec<u32> = indices
            .into_iter()
            .flat_map(|block| {
                let start = block as usize * block_size;
                (start..start.saturating_add(block_size).min(n)).map(|row| row as u32)
            })
            .collect();
        let ids = Array::from_indices(&rows, &[rows.len()], scores.device())?;
        let picked = top_k(&scores.try_gather_last(&ids)?, k)?;
        return ids.try_gather_last(&picked);
    }
    top_k(scores, k)
}

fn index_scores(q: &Array, keys: &Array, weight: &Array, visible: usize) -> Result<Array> {
    // Evaluate after reducing each tile across heads to bound score scratch.
    let per_row = q.shape()[0].max(keys.shape()[1]).saturating_mul(size_of::<f32>());
    let tile = ((32 * 1024 * 1024) / per_row).max(1);
    let mut parts = Vec::with_capacity(visible.div_ceil(tile));
    for start in (0..visible).step_by(tile) {
        let key = keys
            .try_slice(0, start, (start + tile).min(visible))?
            .try_astype(Dtype::F32)?;
        let part = q
            .try_matmul(&key.try_t()?)?
            .try_relu()?
            .try_binary(weight, BinaryOp::Mul)?
            .try_sum_axes(&[0], false)?;
        part.eval()?;
        parts.push(part);
    }
    Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 0)
}

impl Indexer {
    fn rows(
        &self,
        cur: &Array,
        qr: &Array,
        keys: Option<&Array>,
        run: &AttentionRun<'_>,
        tables: (&Array, &Array),
        candidates: &mut Option<Vec<Array>>,
    ) -> Result<Vec<Array>> {
        let span = run.span;
        let cfg = span.topology;
        let t = span.tokens;
        let (h, d) = (cfg.index_heads, cfg.index_dim);
        let iq = self.q.forward(qr)?.try_reshape(&[t, h, d])?.try_transpose(&[1, 0, 2])?;
        let iq = rotate(&iq, tables.0, tables.1, cfg.rope_dim)?.try_astype(Dtype::F32)?;
        let scale = Array::scalar(div(1.0, sqrt((d * h) as f32)), span.device)?;
        let iw = self
            .projection
            .forward(cur)?
            .try_astype(Dtype::F32)?
            .try_binary(&scale, BinaryOp::Mul)?;
        let mut rows = Vec::with_capacity(t);
        let mut blocks = Vec::new();
        for row in 0..t {
            let visible = (span.offset + row + 1) / run.plan.ratio;
            let Some(keys) = keys.filter(|_| visible > 0) else {
                rows.push(Array::from_indices(&[], &[0], span.device)?);
                blocks.push(Array::from_indices(&[], &[0], span.device)?);
                continue;
            };
            let query = iq.try_slice(1, row, row + 1)?.try_reshape(&[h, d])?;
            let weight = iw.try_slice(0, row, row + 1)?.try_reshape(&[h, 1])?;
            let scores = index_scores(&query, keys, &weight, visible)?;
            let mut restriction = None;
            if let Some(candidate) = cfg.candidate {
                if run.layer == candidate.source {
                    blocks.push(candidate_blocks(&scores, candidate, visible)?);
                } else if run.layer > candidate.source {
                    restriction = candidates.as_ref().map(|v| (&v[row], candidate.block));
                }
            }
            let chosen = select(&scores, cfg.index_top_k, restriction)?;
            chosen.eval()?;
            rows.push(chosen);
        }
        if cfg.candidate.is_some_and(|c| c.source == run.layer) {
            *candidates = Some(blocks);
        }
        Ok(rows)
    }
}

pub(super) struct AttentionRun<'a> {
    pub span: &'a Span<'a>,
    pub layer: usize,
    pub plan: Schedule,
}

impl Attention {
    pub(super) fn forward(
        &self,
        x: &Array,
        run: &AttentionRun<'_>,
        stores: &mut [LayerState],
        selections: &mut Selections,
        candidates: &mut Option<Vec<Array>>,
    ) -> Result<Array> {
        let span = run.span;
        let (t, h, d) = (span.tokens, span.config.num_heads, span.config.head_dim);
        let cur = self.norm.forward(x)?.try_reshape(&[t, span.config.hidden_size])?;
        let qr = self.qa_norm.forward(&self.qa.forward(&cur)?)?;
        let q = self
            .qb
            .forward(&qr)?
            .try_reshape(&[t, h, d])?
            .try_transpose(&[1, 0, 2])?;
        let raw = self.kv_norm.forward(&self.kv.forward(&cur)?)?;
        let (cos, sin) = if run.plan.ratio == 0 {
            span.tables(span.offset, t, 0)?
        } else {
            let cfg = span.topology;
            crate::rope::scaled_tables(
                span.offset as u32,
                t,
                cfg.rope_dim,
                cfg.compressed_base,
                &cfg.compressed_scaling,
                (span.offset + t) as u64,
                span.device,
            )?
        };
        let rope = span.topology.rope_dim;
        let q = rotate(&q, &cos, &sin, rope)?;
        let raw = rotate(&raw, &cos, &sin, rope)?;
        let old = stores[run.layer].raw.as_ref();
        let raw_start = span.offset - old.map_or(0, |a| a.shape()[0]);
        let all_raw = append(old, raw)?;
        let keep = span.topology.window.min(span.offset + t);
        stores[run.layer].raw = Some(
            all_raw
                .try_slice(0, all_raw.shape()[0] - keep, all_raw.shape()[0])?
                .try_copy()?,
        );
        if let Some(compressor) = &self.compressor {
            compressor.append(&cur, span, run.plan.ratio, &mut stores[run.layer])?;
        }
        if let Some(indexer) = &self.indexer {
            selections[run.layer] = Some(indexer.rows(
                &cur,
                &qr,
                stores[run.plan.kv].index.as_ref(),
                run,
                (&cos, &sin),
                candidates,
            )?);
        }

        let mut out = Vec::with_capacity(t);
        let scale = Array::scalar(div(1.0, sqrt(d as f32)), span.device)?;
        let sinks = self.sinks.try_reshape(&[h, 1])?;
        for row in 0..t {
            let end = span.offset + row + 1;
            let start = end.saturating_sub(span.topology.window);
            let raw = all_raw.try_slice(0, start - raw_start, end - raw_start)?;
            let all = if let (Some(comp), Some(ids)) = (
                stores[run.plan.kv].compressed.as_ref(),
                selections[run.plan.index].as_ref(),
            ) && run.plan.ratio != 0
                && ids[row].size() > 0
            {
                Array::try_concatenate(&[&raw, &comp.try_take_rows(&ids[row])?], 0)?
            } else {
                raw
            };
            let q = q
                .try_slice(1, row, row + 1)?
                .try_reshape(&[h, d])?
                .try_astype(Dtype::F32)?;
            let kv = all.try_astype(Dtype::F32)?;
            out.push(
                attend(&q, &kv, &sinks, &scale)?
                    .try_astype(x.dtype())?
                    .try_reshape(&[h, 1, d])?,
            );
        }
        let out = Array::try_concatenate(&out.iter().collect::<Vec<_>>(), 1)?;
        let out = rotate(&out, &cos, &sin.try_neg()?, rope)?.try_transpose(&[1, 0, 2])?;
        let group = h / self.out_a.len();
        let groups = self
            .out_a
            .iter()
            .enumerate()
            .map(|(g, a)| {
                a.forward(
                    &out.try_slice(1, g * group, (g + 1) * group)?
                        .try_reshape(&[t, group * d])?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let projected = self
            .out_b
            .forward(&Array::try_concatenate(&groups.iter().collect::<Vec<_>>(), -1)?)?;
        projected.try_reshape(&[1, t, span.config.hidden_size])
    }
}

fn attend(q: &Array, kv: &Array, sinks: &Array, scale: &Array) -> Result<Array> {
    let scores = q.try_matmul(&kv.try_t()?)?.try_binary(scale, BinaryOp::Mul)?;
    let probs = Array::try_concatenate(&[&scores, sinks], 1)?
        .try_softmax(-1)?
        .try_slice(-1, 0, kv.shape()[0])?;
    probs.try_matmul(kv)
}

pub(super) fn checked_end(offset: usize, tq: usize) -> Result<usize> {
    let off = offset;
    let len = off
        .checked_add(tq)
        .ok_or_else(|| Error::InvalidArgument(format!("deepseek41: CSA2 offset overflow ({off}+{tq})")))?;
    if len > 1 << 24 {
        return Err(Error::InvalidArgument(format!("deepseek41: context {len} > 16777216")));
    }
    Ok(len)
}

#[cfg(test)]
mod tests;
