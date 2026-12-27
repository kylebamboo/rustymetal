use crate::alloc::Storage;
use crate::eval::NodeEncoder;
use crate::{Array, Dtype, Error, Result};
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
    tree_capacity: usize,
}

impl Shape {
    fn new(inputs: &[Array], k: u32) -> Result<Self> {
        let [q, kv, metadata @ ..] = inputs else { return Err(bad_shape()) };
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
        let tree_capacity = match metadata {
            [tree, coeff] if coeff.shape() == [tree::COEFFS] => match tree.shape() {
                &[b, capacity, tree::RECORD] if b == batch && capacity >= blocks => capacity,
                _ => return Err(bad_shape()),
            },
            [sketches, forest, coeff]
                if sketches.shape() == [batch, blocks, route::WORDS]
                    && forest.shape() == [batch, nodes, MOMENT]
                    && coeff.shape() == [tree::COEFFS] => 0,
            _ => return Err(bad_shape()),
        };
        if b != batch
            || batch == 0
            || heads == 0
            || k == 0
            || k > blocks
            || blocks > super::MAX_BLOCKS
            || !q.is_row_major()
            || metadata.iter().any(|a| !a.is_row_major() || a.dtype() != crate::Dtype::U32)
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
            tree_capacity,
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
        bytes.extend((self.tree_capacity as u32).to_ne_bytes());
        bytes.extend((tree::RECORD as u32).to_ne_bytes());
        bytes
    }
}

pub(super) fn bad_shape() -> Error {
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

fn pipeline(ctx: &kernels::Context, name: impl AsRef<str>, threads: usize) -> Result<Arc<ComputePipeline>> {
    let name = name.as_ref();
    let pipeline = ctx.pipeline(name)?;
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
    let pair = super::super::pair_tag(q_dt, kv_dt)?;

    let route_pso = pipeline(ctx, format!("t1_mla_dyadic_route_{q}_h{}", p.tile), 128)?;
    let moment_pso = pipeline(ctx, "t1_mla_dyadic_moments", 128)?;
    let attend_pso = pipeline(ctx, format!("t1_mla_dyadic_attn_{pair}"), 32)?;
    let merge_pso = pipeline(ctx, format!("t1_mla_dyadic_merge_{q}"), 32)?;
    let keys = scratch_array(ctx, &[p.batch, p.tiles, p.blocks])?;
    let ids = scratch_array(ctx, &[p.batch, p.tiles, p.k])?;
    let residual = scratch_array(ctx, &[p.batch, p.tiles, p.nodes, MOMENT])?;
    let partial = scratch_array(ctx, &[p.batch, p.heads, p.splits, 516])?;
    let params = p.params(scale);
    let input = |i: usize| (ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());

    enc.set_pipeline(&route_pso);
    let (qbuf, qoff) = input(0);
    let (tree, off) = input(2);
    let (coeff, coeff_off) = input(3);
    enc.set_buffer(0, qbuf, qoff);
    enc.set_buffer(1, tree, off + 2 * WIDTH * 4);
    enc.set_buffer(2, coeff, coeff_off);
    enc.set_buffer(3, keys.buffer(), 0);
    enc.set_buffer(4, ids.buffer(), 0);
    enc.set_bytes(5, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.tiles, p.batch, 1), MTLSize::x(128));

    enc.set_pipeline(&moment_pso);
    enc.set_buffer(0, tree, off);
    enc.set_buffer(1, ids.buffer(), 0);
    enc.set_buffer(2, residual.buffer(), 0);
    enc.set_bytes(3, &params);
    enc.dispatch_threadgroups(MTLSize::new(WIDTH / 32, p.nodes * p.tiles, p.batch), MTLSize::x(128));

    enc.set_pipeline(&attend_pso);
    let (kbuf, koff) = input(1);
    enc.set_buffer(0, qbuf, qoff);
    enc.set_buffer(1, kbuf, koff);
    enc.set_buffer(2, ids.buffer(), 0);
    enc.set_buffer(3, partial.buffer(), 0);
    enc.set_bytes(4, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.heads, p.splits, p.batch), MTLSize::x(32));

    enc.set_pipeline(&merge_pso);
    enc.set_buffer(0, qbuf, qoff);
    enc.set_buffer(1, coeff, coeff_off);
    enc.set_buffer(2, residual.buffer(), 0);
    enc.set_buffer(3, partial.buffer(), 0);
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &params);
    enc.dispatch_threadgroups(MTLSize::new(p.heads, p.batch, 1), MTLSize::x(32));

    scratch.extend([keys, ids, residual, partial]);
    Ok(4)
}

pub(crate) fn encode_seal(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    (first, blocks): (usize, usize),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[batch, capacity, tree::RECORD] = node.shape() else { return Err(bad_shape()) };
    let packed = |a: &Array| a.dtype() == Dtype::U32 && a.offset() == 0 && a.is_row_major();
    let (prefix, coeff, old_capacity) = match inputs {
        [_, _] if first == 0 => (0, 1, 0),
        [old, _, _] if first != 0 => {
            let &[old_b, old_cap, tree::RECORD] = old.shape() else { return Err(bad_shape()) };
            if old_b != batch || !packed(old) {
                return Err(bad_shape());
            }
            (1, 2, old_cap)
        }
        _ => return Err(bad_shape()),
    };
    let kv = &inputs[prefix];
    let &[b, 1, rows, WIDTH] = kv.shape() else { return Err(bad_shape()) };
    let kv_bs = usize::try_from(kv.strides()[0]).map_err(|_| bad_shape())?;
    if batch == 0 || batch != b || first >= blocks || blocks > capacity || capacity > super::MAX_BLOCKS
        || blocks > rows.saturating_sub(SINK) / PAGE || old_capacity < first || old_capacity > super::MAX_BLOCKS
        || kv.strides()[2..] != [WIDTH as isize, 1]
        || (b > 1 && kv_bs < rows * WIDTH) || inputs[coeff].shape() != [tree::COEFFS]
        || !packed(node) || !packed(&inputs[coeff])
    {
        return Err(bad_shape());
    }
    let mut params = (kv_bs as u64).to_ne_bytes().to_vec();
    params.extend([first as u32, capacity as u32, old_capacity as u32, 0].into_iter().flat_map(u32::to_ne_bytes));
    let mut dispatches = 1;
    if first != 0 && !std::ptr::eq(out, &*ins[0]) {
        let copy = pipeline(ctx, "t1_mla_dyadic_tree_copy", 128)?;
        enc.set_pipeline(&copy);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_bytes(2, &params);
        enc.dispatch_threadgroups(MTLSize::new((first * tree::RECORD).div_ceil(128), batch, 1), MTLSize::x(128));
        dispatches += 1;
    }
    let dt = super::super::dt_tag(kv.dtype())?;
    let seal = pipeline(ctx, format!("t1_mla_page_moments_{dt}"), 128)?;
    enc.set_pipeline(&seal);
    enc.set_buffer(0, ins[prefix].buffer(), kv.offset() * kv.dtype().size());
    enc.set_buffer(1, ins[coeff].buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &params);
    enc.dispatch_threadgroups(MTLSize::new(blocks - first, batch, 1), MTLSize::x(128));
    if first / 2 != blocks / 2 {
        let merge = pipeline(ctx, "t1_mla_dyadic_tree_merge", 32)?;
        enc.set_pipeline(&merge);
        enc.set_buffer(0, out.buffer(), 0);
        for level in 1..=blocks.ilog2() {
            let pages = 1 << level;
            let start = first / pages;
            let end = blocks / pages;
            if end == start {
                break;
            }
            let params: Vec<_> = [start as u32, capacity as u32, pages as u32, 0].into_iter().flat_map(u32::to_ne_bytes).collect();
            enc.set_bytes(1, &params);
            enc.dispatch_threadgroups(MTLSize::new(WIDTH / 32, end - start, batch), MTLSize::x(32));
            dispatches += 1;
        }
    }
    Ok(dispatches)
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
