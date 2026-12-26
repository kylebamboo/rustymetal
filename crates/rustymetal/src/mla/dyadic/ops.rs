use crate::alloc::Storage;
use crate::eval::NodeEncoder;
use crate::{Array, Error, Result};
use kernels::metal::{ComputePipeline, MTLSize};
use std::sync::Arc;

use super::{CONTENT, MOMENT, PAGE, SINK, WIDTH, attention, route, splits, tile, tree};

struct Shape {
    batch: usize,
    heads: usize,
    rows: usize,
    blocks: usize,
    nodes: usize,
    k: usize,
    tiles: usize,
    tile: usize,
    splits: usize,
    kv_bs: usize,
}

impl Shape {
    fn new(inputs: &[Array], k: u32) -> Result<Self> {
        let [q, kv, sketches, forest, coeff] = inputs else {
            return Err(bad_shape());
        };
        let &[batch, heads, 1, WIDTH] = q.shape() else {
            return Err(bad_shape());
        };
        let &[b, 1, rows, WIDTH] = kv.shape() else {
            return Err(bad_shape());
        };
        let blocks = rows.saturating_sub(SINK + 1) / PAGE;
        let nodes = blocks.count_ones() as usize;
        let k = k as usize;
        let h_tile = tile(heads);
        let kv_bs = usize::try_from(kv.strides()[0]).map_err(|_| bad_shape())?;
        if b != batch
            || batch == 0
            || heads == 0
            || k == 0
            || k > blocks
            || blocks > super::MAX_BLOCKS
            || sketches.shape() != [batch, blocks, route::WORDS]
            || forest.shape() != [batch, nodes, MOMENT]
            || coeff.shape() != [tree::COEFFS]
            || !q.is_row_major()
            || [sketches, forest, coeff].iter().any(|a| !a.is_row_major() || a.dtype() != crate::Dtype::U32)
            || !kv.offset().is_multiple_of(4)
            || kv.strides()[2..] != [WIDTH as isize, 1]
            || (batch > 1 && kv_bs < rows * WIDTH)
            || !kv_bs.is_multiple_of(4)
        {
            return Err(bad_shape());
        }
        Ok(Self {
            batch,
            heads,
            rows,
            blocks,
            nodes,
            k,
            tiles: heads.div_ceil(h_tile),
            tile: h_tile,
            splits: splits(k),
            kv_bs,
        })
    }

    fn params(&self, scale: u32) -> Vec<u8> {
        let mut bytes: Vec<_> = [
            self.heads as u32,
            self.rows as u32,
            self.blocks as u32,
            self.k as u32,
            self.nodes as u32,
            self.tile as u32,
            self.splits as u32,
            scale,
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect();
        bytes.extend((self.kv_bs as u64).to_ne_bytes());
        bytes
    }
}

fn bad_shape() -> Error {
    Error::InvalidArgument("invalid dyadic sparse MLA input layout".into())
}

fn scratch_array(ctx: &kernels::Context, dims: &[usize]) -> Result<Arc<Storage>> {
    let bytes = dims
        .iter()
        .try_fold(4usize, |n, dim| n.checked_mul(*dim))
        .filter(|&n| n <= ctx.max_buffer_length)
        .ok_or_else(|| Error::Unsupported("dyadic sparse MLA scratch exceeds Metal buffer limit".into()))?;
    Ok(Arc::new(Storage::alloc(bytes)?))
}

fn pipeline(ctx: &kernels::Context, name: String, threads: usize) -> Result<Arc<ComputePipeline>> {
    let pipeline = ctx.pipeline(&name)?;
    if pipeline.max_total_threads_per_threadgroup() < threads || pipeline.static_threadgroup_memory_length() > 16 * 1024
    {
        return Err(Error::Unsupported(format!(
            "dyadic sparse MLA pipeline {name} exceeds threadgroup limits"
        )));
    }
    Ok(pipeline)
}

pub(in crate::mla) fn encode(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    (scale, budget): (u32, u32),
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let p = Shape::new(inputs, budget)?;
    let q_dt = inputs[0].dtype();
    let kv_dt = inputs[1].dtype();
    let q = super::super::dt_tag(q_dt)?;
    let kv = super::super::dt_tag(kv_dt)?;
    let pair = super::super::pair_tag(q_dt, kv_dt)?;

    let route_pso = pipeline(ctx, format!("t1_mla_dyadic_route_{q}_h{}", p.tile), 128)?;
    let moment_pso = pipeline(ctx, format!("t1_mla_dyadic_moments_{kv}"), 128)?;
    let attend_pso = pipeline(ctx, format!("t1_mla_dyadic_attn_{pair}"), 32)?;
    let merge_pso = pipeline(ctx, format!("t1_mla_dyadic_merge_{q}"), 32)?;
    let keys = scratch_array(ctx, &[p.batch, p.tiles, p.blocks])?;
    let ids = scratch_array(ctx, &[p.batch, p.tiles, p.k])?;
    let residual = scratch_array(ctx, &[p.batch, p.tiles, p.nodes, MOMENT])?;
    let partial = scratch_array(ctx, &[p.batch, p.heads, p.splits, 516])?;
    let params = p.params(scale);
    let input = |i: usize| (ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());

    enc.set_pipeline(&route_pso);
    for (slot, i) in [0, 2, 4].into_iter().enumerate() {
        let (buf, off) = input(i);
        enc.set_buffer(slot, buf, off);
    }
    enc.set_buffer(3, keys.buffer(), 0);
    enc.set_buffer(4, ids.buffer(), 0);
    enc.set_bytes(5, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.tiles, p.batch, 1), MTLSize::x(128));

    enc.set_pipeline(&moment_pso);
    for (slot, i) in [1, 4, 3].into_iter().enumerate() {
        let (buf, off) = input(i);
        enc.set_buffer(slot, buf, off);
    }
    enc.set_buffer(3, ids.buffer(), 0);
    enc.set_buffer(4, residual.buffer(), 0);
    enc.set_bytes(5, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.nodes, p.tiles, p.batch), MTLSize::x(128));

    enc.set_pipeline(&attend_pso);
    let (qbuf, qoff) = input(0);
    let (kbuf, koff) = input(1);
    enc.set_buffer(0, qbuf, qoff);
    enc.set_buffer(1, kbuf, koff);
    enc.set_buffer(2, ids.buffer(), 0);
    enc.set_buffer(3, partial.buffer(), 0);
    enc.set_bytes(4, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.heads, p.splits, p.batch), MTLSize::x(32));

    enc.set_pipeline(&merge_pso);
    let (coeff, off) = input(4);
    enc.set_buffer(0, qbuf, qoff);
    enc.set_buffer(1, coeff, off);
    enc.set_buffer(2, residual.buffer(), 0);
    enc.set_buffer(3, partial.buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.heads, p.batch, 1), MTLSize::x(32));

    scratch.extend([keys, ids, residual, partial]);
    Ok(4)
}

pub(in crate::mla) fn run_cpu((scale, budget): (u32, u32), inputs: &[Array], ins: &[Arc<Storage>]) -> Result<Vec<u32>> {
    let p = Shape::new(inputs, budget)?;
    let read = |i: usize, start: usize, n: usize| {
        let lo = inputs[i].offset() + start;
        ins[i].read_bits_range(inputs[i].dtype(), lo, lo + n)
    };
    let q_dt = inputs[0].dtype();
    let kv_dt = inputs[1].dtype();
    let coeff = read(4, 0, tree::COEFFS)?;
    let phase = tree::Phase::new(&coeff);
    let scale = f32::from_bits(scale);
    let mut result = Vec::with_capacity(p.batch * p.heads * CONTENT);
    for b in 0..p.batch {
        let q: Vec<_> = read(0, b * p.heads * WIDTH, p.heads * WIDTH)?
            .into_iter()
            .map(|v| q_dt.load(v))
            .collect();
        let kv: Vec<_> = read(1, b * p.kv_bs, p.rows * WIDTH)?
            .into_iter()
            .map(|v| kv_dt.load(v))
            .collect();
        let sketches = read(2, b * p.blocks * route::WORDS, p.blocks * route::WORDS)?;
        let forest: Vec<_> = read(3, b * p.nodes * MOMENT, p.nodes * MOMENT)?
            .into_iter()
            .map(f32::from_bits)
            .collect();
        for tile in q.chunks(p.tile * WIDTH) {
            let query: Vec<_> = tile
                .as_chunks::<WIDTH>()
                .0
                .iter()
                .map(|head| route::sketch(head, &coeff))
                .collect();
            let ids = route::select(&query, &sketches, p.k);
            let residual = attention::residuals(&kv, &forest, &ids, &phase);
            for head in tile.as_chunks::<WIDTH>().0 {
                result.extend(
                    attention::attend(head, &kv, p.blocks, &ids, &residual, &phase, scale)
                        .into_iter()
                        .map(|v| q_dt.store(v)),
                );
            }
        }
    }
    Ok(result)
}
