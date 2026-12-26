use super::routing::{LruRouteState, MAX_RECENT_BLOCKS, SignSketchTable, sketch};
use super::{DyadicLayerState, DyadicRope};
use crate::alloc::Storage;
use crate::array::Prim;
use crate::eval::NodeEncoder;
use crate::kvcache::tq4::{sealed::Attention, u32_of};
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

pub(crate) const ROUTE_INPUT_COUNT: usize = 3;
pub(super) const HEADER: usize = 2 + MAX_RECENT_BLOCKS;
pub(super) const THREADS: usize = 128;
const MASK_WORDS: usize = 16;
const SHAPE_ERROR: &str = "dyadic route state shape or dtype mismatch";
const LIMIT_ERROR: &str = "dyadic routing buffer exceeds Metal allocation limit";

pub(super) fn route_words(heads: usize, stride: usize, prefix: usize, max: usize) -> Result<usize> {
    heads
        .checked_mul(stride)
        .and_then(|n| n.checked_add(prefix))
        .filter(|&n| n <= max / size_of::<u32>())
        .ok_or_else(|| Error::Unsupported(LIMIT_ERROR.into()))
}

fn mask(rope: &DyadicRope) -> [u32; MASK_WORDS] {
    let mut mask = [0; MASK_WORDS];
    for (a, b, theta) in rope.pairs() {
        if reference::ops::mul(theta, 63.0) >= std::f32::consts::FRAC_PI_2 {
            for col in [a, b] {
                mask[col / 32] |= 1 << (col % 32);
            }
        }
    }
    mask
}

impl DyadicLayerState {
    pub(super) fn sketches_on_gpu(&mut self, capacity: usize) -> Result<Array> {
        let blocks = self.sketches.blocks();
        if let Some((cached, array)) = &self.gpu_sketches
            && *cached == blocks
            && (blocks == 0 || array.shape()[1] == capacity)
        {
            return Ok(array.clone());
        }
        let array = upload_sketches(&self.sketches, &self.rope, capacity)?;
        self.gpu_sketches = Some((blocks, array.clone()));
        Ok(array)
    }

    pub(super) fn next_route(
        &mut self,
        q: &Array,
        prior: Option<&Array>,
        capacity: usize,
        p: Attention,
    ) -> Result<Array> {
        let heads = self.routes.len();
        let blocks = self.sketches.blocks();
        let k = self.config.top_k.min(blocks);
        let max = crate::context()?.max_buffer_length;
        route_words(heads, HEADER + k, 0, max)?;
        let prior = match prior.filter(|a| a.is_evaluated()) {
            Some(a) => a.clone(),
            None => {
                let mut packed = vec![0; route_words(heads, HEADER, 0, max)?];
                for (state, dst) in self.routes.iter().zip(packed.as_chunks_mut::<HEADER>().0) {
                    state.write(dst);
                }
                Array::from_indices(&packed, &[heads, HEADER], Device::Gpu)?
            }
        };
        check_previous(&prior, heads)?;
        if k > MAX_RECENT_BLOCKS && k < blocks {
            return host_route(q, &prior, &self.sketches, &self.rope, k);
        }
        let sketches = self.sketches_on_gpu(capacity)?;
        gpu_route(q, sketches, prior, heads, k, p)
    }
}

fn upload_sketches(
    table: &SignSketchTable,
    rope: &DyadicRope,
    capacity: usize,
) -> Result<Array> {
    let heads = table.heads();
    let n = table.blocks();
    let width = rope.dim().div_ceil(32);
    let cap = if n == 0 { 0 } else { capacity };
    let stride = cap
        .checked_mul(width)
        .filter(|_| cap >= n)
        .ok_or_else(|| Error::Unsupported(LIMIT_ERROR.into()))?;
    let size = route_words(
        heads,
        stride,
        MASK_WORDS + usize::from(n == 0),
        crate::context()?.max_buffer_length,
    )?;
    // Put the CPU mask before the bound sketch view. The encoder reads only this
    // immutable prefix to populate constants, so the GPU never reads it as sketches.
    let mut packed = vec![0; size];
    packed[..MASK_WORDS].copy_from_slice(&mask(rope));
    if n != 0 {
        for (head, dst) in packed[MASK_WORDS..].chunks_exact_mut(stride).enumerate() {
            let src = table.head_words(head);
            dst[..src.len()].copy_from_slice(src);
        }
    }
    let a = Array::from_indices(&packed, &[size], Device::Gpu)?.try_slice(0, MASK_WORDS, size)?;
    if n == 0 {
        Ok(a)
    } else {
        a.try_reshape(&[heads, cap, width])
    }
}

fn gpu_route(
    q: &Array,
    sketches: Array,
    prior: Array,
    heads: usize,
    k: usize,
    p: Attention,
) -> Result<Array> {
    check_previous(&prior, heads)?;
    Array::op(
        Prim::KvSealedAttention(p),
        Dtype::U32,
        vec![heads, HEADER + k],
        Device::Gpu,
        vec![q.clone(), sketches, prior],
    )
}

fn check_previous(a: &Array, heads: usize) -> Result<()> {
    if a.dtype() != Dtype::U32
        || a.device() != Device::Gpu
        || !a.is_row_major()
        || !matches!(a.shape(), &[h, stride] if h == heads && stride >= HEADER)
    {
        return Err(Error::Unsupported(SHAPE_ERROR.into()));
    }
    Ok(())
}

pub(super) fn host_route(
    q: &Array,
    prior: &Array,
    table: &SignSketchTable,
    rope: &DyadicRope,
    k: usize,
) -> Result<Array> {
    let hkv = table.heads();
    check_previous(prior, hkv)?;
    let query = q.to_vec()?;
    let previous = prior.to_bits()?;
    let stride = HEADER + k;
    let mut output = vec![0; hkv * stride];
    for (h, ((group, prev), out)) in query
        .chunks_exact(query.len() / hkv)
        .zip(previous.chunks_exact(prior.shape()[1]))
        .zip(output.chunks_exact_mut(stride))
        .enumerate()
    {
        let mut route = LruRouteState::read(prev);
        let signs: Vec<_> = group
            .chunks_exact(rope.dim())
            .map(|row| sketch(rope, row))
            .collect();
        let selected = route.select(table, h, &signs, rope.dim(), k);
        route.record(&selected, table.blocks());
        route.write(&mut out[..HEADER]);
        for (dst, id) in out[HEADER..].iter_mut().zip(selected) {
            *dst = u32_of(id, "dyadic selected block")?;
        }
    }
    Array::from_indices(&output, &[hkv, stride], Device::Gpu)
}

pub(super) fn pipeline_name(dim: usize, dtype: Dtype) -> String {
    format!("t1_tq4_dyadic_route_d{dim}_{}", dtype.name())
}

pub(in crate::kvcache::tq4) fn encode(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    p: Attention,
    (node, inputs): (&Array, &[Array]),
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (q, sketches, prior) = (&inputs[0], &inputs[1], &inputs[2]);
    let (heads, stride) = (node.shape()[0], node.shape()[1]);
    let (blocks, k) = (p.sealed as usize, stride - HEADER);
    let dim = q.shape()[3];
    check_previous(prior, heads)?;
    let capacity = match *sketches.shape() {
        [1] if blocks == 0 => 0,
        [h, cap, w] if h == heads && cap >= blocks && w == dim / 32 => cap,
        _ => return Err(Error::Unsupported(SHAPE_ERROR.into())),
    };
    if heads == 0 || q.shape()[1] < heads || !q.shape()[1].is_multiple_of(heads)
        || sketches.dtype() != Dtype::U32
        || sketches.offset() != MASK_WORDS
        || k > blocks
        || (k < blocks && k > MAX_RECENT_BLOCKS)
    {
        return Err(Error::Unsupported(SHAPE_ERROR.into()));
    }
    let name = pipeline_name(dim, q.dtype());
    let pso = ctx.pipeline(&name)?;
    super::super::sealed::ops::check_sealed_threads(
        &name,
        THREADS,
        pso.max_total_threads_per_threadgroup(),
    )?;
    let mut params = [0; 5 + MASK_WORDS];
    params[..5].copy_from_slice(&[
        u32_of(q.shape()[1] / heads, "dyadic GQA group")?,
        p.sealed,
        u32_of(capacity, "dyadic plane capacity")?,
        u32_of(k, "dyadic selected blocks")?,
        u32_of(prior.shape()[1], "dyadic route stride")?,
    ]);
    ins[1].buffer().read(0, &mut params[5..])?;
    enc.set_pipeline(&pso);
    for (i, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    let mut bytes = [0; (5 + MASK_WORDS) * size_of::<u32>()];
    for (word, dest) in params.into_iter().zip(bytes.as_chunks_mut::<{ size_of::<u32>() }>().0) {
        dest.copy_from_slice(&word.to_ne_bytes());
    }
    enc.set_bytes(4, &bytes);
    enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(THREADS));
    Ok(1)
}
