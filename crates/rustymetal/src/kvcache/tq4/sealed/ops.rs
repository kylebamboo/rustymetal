//! Lazy graph operations and CPU/Metal dispatch for sealed KV.

use super::super::dyadic::{metal_ops, route_ops, sub16_ops};
use super::{keqv, u32_of};
use crate::alloc::Storage;
use crate::array::{Array, Prim, invalid};
use crate::layout::{Win, span, strided_offset};
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use reference::fp::f16_to_f32;
use reference::tq4::{self, BLOCK, CodeWidth, QS_WORDS_PER_BLOCK, SEAL_ROWS, SINK_ROWS};
use std::sync::Arc;

pub(crate) fn seal_64(
    x: &Array,
    layer: u32,
    is_v: bool,
    width: CodeWidth,
) -> Result<(Array, Array, Array)> {
    let &[1, h, n, d] = x.shape() else {
        return Err(invalid("seal_64 requires [1, Hkv, T, D]".into()));
    };
    if d == 0 || !d.is_multiple_of(BLOCK) || d > 1024 {
        return Err(invalid("seal_64 requires 1..=16 H64 groups".into()));
    }
    if h == 0
        || n == 0
        || !n.is_multiple_of(SEAL_ROWS)
        || !matches!(x.dtype(), Dtype::BF16 | Dtype::F16)
    {
        return Err(invalid(
            "seal_64 requires complete 64-row blocks of 16-bit KV".into(),
        ));
    }
    let x = x.try_contiguous()?;
    let mean = Array::op(
        Prim::KvSealedMean,
        Dtype::F16,
        vec![1, h, n / SEAL_ROWS, d],
        x.device(),
        vec![x.clone()],
    )?;
    let groups = d / BLOCK;
    let words = groups * width.words();
    let half_words = x.size() / BLOCK * width.words() * 2;
    let packed = Array::op(
        Prim::KvSealedEncode { layer, is_v, width },
        Dtype::F16,
        vec![half_words + x.size() / BLOCK],
        x.device(),
        vec![x, mean.clone()],
    )?;
    let qs = packed.fast_bytes_view(Dtype::U32, vec![1, h, n, words], 0)?;
    let meta = packed.fast_bytes_view(Dtype::F16, vec![1, h, n, groups], half_words)?;
    Ok((qs, meta, mean))
}

struct View<'a> {
    array: &'a Array,
    bits: Win<u32>,
}

impl<'a> View<'a> {
    fn new(array: &'a Array, storage: &Storage) -> Result<Self> {
        let (lo, hi) = span(array.shape(), array.strides(), array.offset());
        Ok(Self {
            array,
            bits: Win::new(storage.read_bits_range(array.dtype(), lo, hi)?, lo),
        })
    }

    fn raw(&self, h: usize, t: usize, c: usize) -> u32 {
        let s = self.array.strides();
        let shape = self.array.shape();
        let index = (h * shape[2] + t) * shape[3] + c;
        self.bits[strided_offset(index, shape, s, self.array.offset())]
    }

    fn float(&self, h: usize, t: usize, c: usize) -> f32 {
        self.array.dtype().load(self.raw(h, t, c))
    }
}

fn side_value(
    views: &[View<'_>],
    h: usize,
    t: usize,
    d: usize,
    seal: usize,
    width: CodeWidth,
) -> f32 {
    if t < SINK_ROWS {
        return views[0].float(h, t, d);
    }
    let row = t - SINK_ROWS;
    if row >= seal {
        return views[4].float(h, row - seal, d);
    }
    let group = d / BLOCK;
    let mut words = [0; QS_WORDS_PER_BLOCK];
    for (i, w) in words[..width.words()].iter_mut().enumerate() {
        *w = views[1].raw(h, row, group * width.words() + i);
    }
    width.decode(&words, views[2].raw(h, row, group) as u16, d % BLOCK)
}

pub(crate) fn run_cpu(
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
) -> Result<Vec<u32>> {
    if matches!(prim, Prim::KvSealedAttention(p) if p.rotary_half_plus_one != 0) {
        return Err(Error::Unsupported("shared-plane sealed KV requires Fast Gemma 4 attention".into()));
    }
    if matches!(prim, Prim::KvSealedAttention(_))
        && matches!(
            inputs.len(),
            metal_ops::INPUT_COUNT
                | route_ops::ROUTE_INPUT_COUNT
                | sub16_ops::SUB16_ROUTE_INPUT_COUNT
                | sub16_ops::SUB16_SYNC_INPUT_COUNT
        )
    {
        return Err(Error::Unsupported("dyadic sparse Metal decode requires a GPU".into()));
    }
    let views = inputs
        .iter()
        .zip(ins)
        .map(|(a, s)| View::new(a, s))
        .collect::<Result<Vec<_>>>()?;
    let shape = inputs[0].shape();
    let (h, n, d) = (shape[1], shape[2], shape[3]);
    match prim {
        Prim::KvSealedMean => {
            let blocks = n / SEAL_ROWS;
            let block = crate::moe::par_map(h * blocks, |i| {
                let head = i / blocks;
                let start = i % blocks * SEAL_ROWS;
                let rows: Vec<f32> = (0..SEAL_ROWS)
                    .flat_map(|j| {
                        (0..d).map({
                            let x = &views[0];
                            move |c| x.float(head, start + j, c)
                        })
                    })
                    .collect();
                (0..d)
                    .map(|c| u32::from(tq4::seal_mean(&rows, d, c)))
                    .collect::<Vec<_>>()
            })?;
            Ok(block.into_iter().flatten().collect())
        }
        Prim::KvSealedEncode { layer, is_v, width } => {
            let groups = d / BLOCK;
            let encoded = crate::moe::par_map(h * n * groups, |i| -> Result<_> {
                let head = i / (n * groups);
                let row = i / groups % n;
                let group = i % groups;
                let col = group * BLOCK;
                let x = std::array::from_fn(|i| views[0].float(head, row, col + i));
                let mean =
                    std::array::from_fn(|i| views[1].raw(head, row / SEAL_ROWS, col + i) as u16);
                let mask = tq4::sign_mask(u64::from(layer), head as u64, group as u64, is_v)
                    .map_err(invalid)?;
                Ok(tq4::seal_block(&x, &mean, mask, width))
            })?;
            let mut out = Vec::with_capacity(node.size());
            let mut meta = Vec::with_capacity(encoded.len());
            for item in encoded {
                let (qs, m) = item?;
                for &w in &qs[..width.words()] {
                    out.extend([w & 0xffff, w >> 16]);
                }
                meta.push(u32::from(m));
            }
            out.extend(meta);
            Ok(out)
        }
        Prim::KvSealedAttention(p) => {
            let (kv_h, sealed) = (inputs[1].shape()[1], p.sealed as usize);
            let rows = crate::moe::par_map(h * n, |i| {
                let (qh, row) = (i / n, i % n);
                let kv = qh / (h / kv_h);
                let pos = p.offset as usize + row;
                let q: Vec<f32> = (0..d).map(|c| views[0].float(qh, row, c)).collect();
                let rel = |j: usize| {
                    views.get(11).map_or(0.0, |v| {
                        v.float(qh, row, (pos - j).min(v.array.shape()[3] - 1))
                    })
                };
                let fresh = p.fresh_start as usize;
                let read_live = |j: usize| {
                    fresh != 0
                        && (fresh..SINK_ROWS + sealed).contains(&j)
                        && pos + 1 < SINK_ROWS + ((j - SINK_ROWS) / SEAL_ROWS + 1) * SEAL_ROWS
                };
                let key = |j, c| {
                    if read_live(j) {
                        views[12].float(kv, j - fresh, c)
                    } else {
                        side_value(&views[1..6], kv, j, c, sealed, p.k_width)
                    }
                };
                let value = |j, c| {
                    if read_live(j) {
                        views[13].float(kv, j - fresh, c)
                    } else {
                        side_value(&views[6..11], kv, j, c, sealed, p.v_width)
                    }
                };
                let result = tq4::sealed_attention_row(
                    &q,
                    u64::from(p.layer),
                    kv as u64,
                    sealed,
                    pos + 1,
                    f32::from_bits(p.scale),
                    p.relative,
                    key,
                    value,
                    |b, c| f16_to_f32(views[4].raw(kv, b, c) as u16),
                    |b, c| f16_to_f32(views[9].raw(kv, b, c) as u16),
                    rel,
                    read_live,
                )?;
                let dtype = node.dtype();
                if p.gated {
                    let gate = &views[11];
                    return Ok(result
                        .into_iter()
                        .enumerate()
                        .map(|(c, value)| {
                            let g = reference::inkling2::sigmoid_f32(gate.float(qh, row, c));
                            reference::ops::mul(
                                dtype.load(dtype.store(value)),
                                dtype.load(dtype.store(g)),
                            )
                        })
                        .collect());
                }
                Ok::<_, String>(result)
            })?;
            let mut out = Vec::with_capacity(node.size());
            for row in rows {
                out.extend(
                    row.map_err(invalid)?
                        .into_iter()
                        .map(|v| node.dtype().store(v)),
                );
            }
            Ok(out)
        }
        _ => Err(Error::Internal("unexpected sealed KV primitive".into())),
    }
}

pub(in crate::kvcache::tq4) fn bytes<const N: usize>(p: [u32; N]) -> Vec<u8> {
    p.into_iter().flat_map(u32::to_le_bytes).collect()
}

pub(super) fn select_sealed_dispatch(
    fast: bool, d: usize, h: usize, hkv: usize, tq: usize, offset: usize,
) -> (&'static str, usize, usize, usize) {
    let body = (offset + tq).saturating_sub(SINK_ROWS);
    let exact_split_rows = body.div_ceil(SEAL_ROWS * 64).max(4) * SEAL_ROWS;
    if !fast {
        let tile = if d == 512 { 2 } else { 4 };
        return ("kv_tq4_sealed_attention", tile, 1, exact_split_rows);
    }
    if tq > 16 {
        let tile = if d <= 128 { 16 } else { 8 };
        return ("t1_tq4_sealed_prefill", tile, 1, exact_split_rows);
    }
    // D=512 uses the single-row specialization to avoid register spills.
    let tile = match d {
        512 => 1,
        256 => 2,
        _ => 4,
    };
    let tg_rows = hkv * (h / hkv * tq).div_ceil(tile);
    let max_splits = 256usize.div_ceil(tg_rows.max(1)).clamp(1, 64);
    let min_blocks = if d == 512 || tg_rows <= 16 { 1 } else { 2 };
    let split_rows = body.div_ceil(SEAL_ROWS).div_ceil(max_splits).max(min_blocks) * SEAL_ROWS;
    ("t1_tq4_sealed_decode", tile, body.div_ceil(split_rows).max(1), split_rows)
}

fn sealed_attention_threads(fast: bool, tq: usize) -> usize {
    match (fast, tq > 16) {
        (false, _) => 32,
        (true, false) => 128,
        (true, true) => 256,
    }
}

const SEALED_MERGE_THREADS: usize = 128;
const SEALED_MERGE_ROWS: usize = SEALED_MERGE_THREADS / 32;

pub(in crate::kvcache::tq4) fn check_sealed_threads(name: &str, threads: usize, max_threads: usize) -> Result<()> {
    if threads > max_threads {
        return Err(Error::Unsupported(format!(
            "{name}: {threads} threads per threadgroup, pipeline max {max_threads}"
        )));
    }
    Ok(())
}

pub(in crate::kvcache::tq4) fn sealed_split_bytes(rows: usize, splits: usize, d: usize, max_bytes: usize) -> Result<usize> {
    rows.checked_mul(splits)
        .and_then(|x| x.checked_mul(8 * (d + 1)))
        .filter(|&x| x <= max_bytes)
        .ok_or_else(|| Error::Unsupported(
            "sealed attention split buffer exceeds Metal allocation limit".into(),
        ))
}

pub(in crate::kvcache::tq4) fn sealed_merge_pipeline(
    ctx: &kernels::Context, dim: usize, dtype: Dtype,
) -> Result<Arc<kernels::metal::ComputePipeline>> {
    let name = format!("t1_tq4_sealed_merge_d{dim}_{}", dtype.name());
    let pipeline = ctx.pipeline(&name)?;
    check_sealed_threads(&name, SEALED_MERGE_THREADS, pipeline.max_total_threads_per_threadgroup())?;
    Ok(pipeline)
}

pub(in crate::kvcache::tq4) fn encode_sealed_merge(
    enc: &crate::eval::NodeEncoder, merge: &kernels::metal::ComputePipeline,
    (partial, out): (&Storage, &Storage), (gate, gs): (&Array, &Storage), params: &[u8], rows: usize,
) {
    enc.set_pipeline(merge);
    enc.set_buffer(0, partial.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_buffer(2, gs.buffer(), gate.offset() * gate.dtype().size());
    enc.set_bytes(3, params);
    enc.dispatch_threadgroups(MTLSize::x(rows.div_ceil(SEALED_MERGE_ROWS)), MTLSize::x(SEALED_MERGE_THREADS));
}

#[cfg(test)]
#[path = "perf_tests.rs"]
mod perf_tests;

pub(crate) fn encode_gpu(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let x = &inputs[0];
    let (h, n, d) = (x.shape()[1], x.shape()[2], x.shape()[3]);
    let bind = |i: usize| {
        enc.set_buffer(
            i,
            ins[i].buffer(),
            inputs[i].offset() * inputs[i].dtype().size(),
        )
    };
    let dims = [
        u32_of(h, "heads")?,
        u32_of(n, "rows")?,
        u32_of(d, "head dim")?,
    ];
    match prim {
        Prim::KvSealedMean => {
            let pso = ctx.pipeline(&format!("kv_tq4_seal_mean_{}", x.dtype().name()))?;
            enc.set_pipeline(&pso);
            bind(0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &bytes(dims));
            enc.dispatch_threads(MTLSize::x(h * n / SEAL_ROWS * d), MTLSize::x(64));
        }
        Prim::KvSealedEncode { layer, is_v, width } => {
            let pso = ctx.pipeline(&format!("kv_tq4_seal_encode_{}", x.dtype().name()))?;
            enc.set_pipeline(&pso);
            bind(0);
            bind(1);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_buffer(3, out.buffer(), h * n * (d / BLOCK) * width.words() * 4);
            enc.set_bytes(
                4,
                &bytes([
                    dims[0],
                    dims[1],
                    dims[2],
                    layer,
                    u32::from(is_v),
                    width as u32,
                ]),
            );
            let groups = h * n * (d / BLOCK);
            enc.dispatch_threadgroups(MTLSize::x(groups.div_ceil(4)), MTLSize::x(64));
        }
        Prim::KvSealedAttention(p) => {
            if inputs.len() == route_ops::ROUTE_INPUT_COUNT {
                return route_ops::encode((ctx, enc), p, (node, inputs), ins, out);
            }
            if inputs.len() == sub16_ops::SUB16_ROUTE_INPUT_COUNT {
                return sub16_ops::encode_route((ctx, enc), p, (node, inputs), ins, out, scratch);
            }
            if inputs.len() == sub16_ops::SUB16_SYNC_INPUT_COUNT {
                return sub16_ops::encode_sync((ctx, enc), p, inputs, ins, out);
            }
            let capacities = [inputs[2].shape()[2], inputs[4].shape()[2]];
            if [inputs[3].shape()[2], inputs[7].shape()[2], inputs[8].shape()[2]] != [capacities[0]; 3]
                || inputs[9].shape()[2] != capacities[1] || capacities[0] / SEAL_ROWS != capacities[1]
            {
                return Err(Error::Internal("sealed KV K/V capacities disagree".into()));
            }
            if p.rotary_half_plus_one == 0 && inputs.len() == metal_ops::INPUT_COUNT {
                return metal_ops::encode((ctx, enc), p, inputs, ins, out, capacities, scratch);
            }
            let kv = &inputs[1];
            let suffix = crate::kvcache::store::kernel_dt(x.dtype(), kv.dtype());
            let hkv = kv.shape()[1];
            if node.size() == 0 {
                return Ok(0);
            }
            let (family, tile, splits, split_rows) = select_sealed_dispatch(p.fast, d, h, hkv, n, p.offset as usize);
            let threads = sealed_attention_threads(p.fast, n);
            // Correctness invariant: `SHARED_DENSE` omits per-row causal masks inside its V loops,
            // so `n == 1` (`p.tq == 1`) is a hard precondition; `n > 1` (e.g. grammar forced runs)
            // must fall back to the non-shared-dense pipeline.
            let name = if n == 1 && family == "t1_tq4_sealed_decode" && d == 128 && suffix == "f32_kvbf16" {
                "t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense".into()
            } else if p.fast {
                format!("{family}_d{d}_{suffix}")
            } else {
                format!("{family}_{suffix}")
            };
            let pso = ctx.pipeline(&name)?;
            check_sealed_threads(&name, threads, pso.max_total_threads_per_threadgroup())?;
            let merge = if splits > 1 {
                Some(sealed_merge_pipeline(ctx, d, x.dtype())?)
            } else {
                None
            };
            let prefill = p.fast && n > 16;
            let weight = if p.rotary_half_plus_one == 0 { 0 } else { keqv::weight_index(p) };
            let rel = if p.relative { u32_of(inputs[11].shape()[3], "relative extent")? } else { 0 };
            let params = bytes([
                dims[0], dims[1], dims[2], u32_of(hkv, "kv heads")?,
                p.offset, p.sealed, p.layer, p.scale, p.k_width as u32, p.v_width as u32, rel,
                u32_of(capacities[0], "sealed capacity")?, u32_of(capacities[1], "sealed mean capacity")?,
                tile as u32, u32::from(p.gated), u32_of(splits, "sealed splits")?,
                u32_of(split_rows, "sealed split rows")?, p.fresh_start, p.rotary_half_plus_one,
            ]);
            let qrot = if prefill && d >= 128 {
                let size = x.size().checked_mul(x.dtype().size())
                    .filter(|&n| n <= ctx.max_buffer_length)
                    .ok_or_else(|| Error::Unsupported("sealed prefill rotated query exceeds Metal allocation limit".into()))?;
                let rows4 = x.size() / 4;
                u32_of(rows4, "sealed prefill query grid")?;
                let qrot = Arc::new(Storage::alloc(size)?);
                let name = format!("t1_tq4_sealed_qrot_d{d}_{}", x.dtype().name());
                let pso = ctx.pipeline(&name)?;
                check_sealed_threads(&name, 128, pso.max_total_threads_per_threadgroup())?;
                enc.set_pipeline(&pso);
                bind(0);
                enc.set_buffer(1, ins[weight].buffer(), inputs[weight].offset() * inputs[weight].dtype().size());
                enc.set_buffer(2, qrot.buffer(), 0);
                enc.set_bytes(3, &params);
                enc.dispatch_threads(MTLSize::x(rows4), MTLSize::x(128));
                Some(qrot)
            } else {
                None
            };
            enc.set_pipeline(&pso);
            for i in 0..12 {
                bind(i);
            }
            for (side, buffer) in [(12, 15), (13, 16)] {
                let i = if p.fresh_start == 0 { 1 } else { side };
                enc.set_buffer(
                    buffer,
                    ins[i].buffer(),
                    inputs[i].offset() * inputs[i].dtype().size(),
                );
            }
            if p.fast {
                enc.set_buffer(17, ins[weight].buffer(), inputs[weight].offset() * inputs[weight].dtype().size());
            }
            enc.set_buffer(12, out.buffer(), 0);
            let partial = if splits > 1 {
                let bytes = sealed_split_bytes(h * n, splits, d, ctx.max_buffer_length)?;
                Some(Arc::new(Storage::alloc(bytes)?))
            } else {
                None
            };
            enc.set_buffer(14, qrot.as_deref().or(partial.as_deref()).unwrap_or(out).buffer(), 0);
            enc.set_bytes(13, &params);
            enc.dispatch_threadgroups(
                MTLSize::new((h / hkv * n).div_ceil(tile), hkv, splits),
                MTLSize::x(threads),
            );
            if let (Some(partial), Some(merge)) = (partial, merge) {
                let i = if p.gated { 11 } else { 0 };
                encode_sealed_merge(enc, &merge, (&partial, out), (&inputs[i], &ins[i]), &params, h * n);
                scratch.push(partial);
                return Ok(2);
            }
            if let Some(qrot) = qrot {
                scratch.push(qrot);
                return Ok(2);
            }
        }
        _ => return Err(Error::Internal("unexpected sealed KV primitive".into())),
    }
    Ok(1)
}
