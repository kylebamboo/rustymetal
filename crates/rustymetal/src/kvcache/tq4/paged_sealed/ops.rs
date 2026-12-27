use super::seal_tx::{PackedLayer, PagedSealedPageDesc, RawLayer, pad};
use super::dyadic_state::{SparseParams, project};
use crate::alloc::Storage;
use crate::array::Prim;
use crate::{Array, BinaryOp, Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
pub(super) fn attend(
    sealed: &PackedLayer, desc: PagedSealedPageDesc, raw: &RawLayer, fresh: Option<&[Array; 2]>,
    pages: &[u32], q: &Array, sparse: Option<(&Array, &SparseParams)>, offset: usize, layer: usize, scale: f32,
) -> Result<Array> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(Error::InvalidArgument("paged sealed KV attention scale must be finite and nonnegative".into()));
    }
    let q = pad(q, desc.k_channels - desc.v_shared_offset)?.try_contiguous()?;
    let sink = raw.sink.as_ref().ok_or_else(|| crate::Error::Internal("paged sealed KV sink is missing".into()))?;
    let placeholder = &sink.kv;
    let tail = raw.tail.as_ref().map_or(placeholder, |t| &t.kv);
    let table = if pages.is_empty() { &[0] } else { pages };
    let table = Array::from_indices(table, &[table.len()], Device::Gpu)?;
    let args = [
        q.shape()[2], sink.kv[0].shape()[1], offset, pages.len(), layer,
        sealed.widths[0] as usize, sealed.widths[1] as usize, fresh.map_or(0, |kv| kv[0].shape()[2]),
        q.shape()[1] / sink.kv[0].shape()[1], desc.dim,
    ].map(|n| crate::kvcache::u32_of(n, "paged sealed attention dimensions"));
    let mut params = [0; 15];
    for (dest, n) in params.iter_mut().zip(args) {
        *dest = n?;
    }
    params[10] = scale.to_bits();
    crate::eval::fast_attn::check_t1_logical_endpoint(offset as u64 + q.shape()[2] as u64)?;
    let mut inputs = vec![q.clone(), table];
    inputs.extend(sealed.k.iter().chain(&sealed.v).cloned());
    inputs.extend(sink.kv.iter().chain(tail).chain(fresh.unwrap_or(placeholder)).cloned());
    if let Some((pre, cfg)) = sparse
        && use_sparse(&q, fresh, pages, cfg)
    {
        let state = sealed.sparse.as_ref().ok_or_else(|| Error::Internal("paged dyadic metadata is missing".into()))?;
        let forest = raw.forest.as_ref().ok_or_else(|| Error::Internal("paged dyadic forest is missing".into()))?;
        let pre = rotary_scale(pre, cfg)?;
        params[11] = crate::kvcache::u32_of(cfg.config.top_k, "paged sparse top k")?;
        params[12] = cfg.config.delta_mode() as u32;
        params[13] = cfg.config.delta_max().to_bits();
        params[14] = cfg.config.tau_mass().to_bits();
        inputs.extend([project(&pre, &cfg.mask)?, state.sketches.clone(), state.headers.clone(),
            forest.array.clone(), cfg.rope.clone(), pad(&pre, desc.v_shared_offset)?.try_contiguous()?]);
    }
    inputs.push(sealed.page_flags_gpu.clone());
    let out = Array::op(Prim::PagedSealedAttention(params), q.dtype(), q.shape().to_vec(), Device::Gpu, inputs)?;
    if out.shape()[3] == desc.dim {
        Ok(out)
    } else {
        out.try_slice(3, 0, desc.dim)
    }
}

pub(super) fn use_sparse(q: &Array, fresh: Option<&[Array; 2]>, pages: &[u32], cfg: &SparseParams) -> bool {
    q.shape()[2] == 1 && fresh.is_none() && pages.len() > cfg.config.top_k
}

pub(super) fn rotary_scale(pre: &Array, cfg: &SparseParams) -> Result<Array> {
    if cfg.amp == 1.0 || cfg.rotary == 0 {
        return Ok(pre.clone());
    }
    let scaled = pre.try_slice(3, 0, cfg.rotary)?.try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(cfg.amp, Device::Gpu)?, BinaryOp::Mul)?.try_astype(pre.dtype())?;
    if cfg.rotary == pre.shape()[3] {
        Ok(scaled)
    } else {
        Array::try_concatenate(&[&scaled, &pre.try_slice(3, cfg.rotary, pre.shape()[3])?], 3)
    }
}

pub(crate) fn encode(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder), params: [u32; 15],
    inputs: &[Array], ins: &[Arc<Storage>], out: &Storage, scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    use super::super::sealed::ops::{bytes, encode_sealed_merge, sealed_merge_pipeline, sealed_split_bytes};
    let q = &inputs[0];
    let d = q.shape()[3];
    let suffix = crate::kvcache::store::kernel_dt(q.dtype(), inputs[8].dtype());
    let sparse = params[11] != 0;
    let family = if sparse { "sparse" } else { "attend" };
    let name = format!("t1_tq4_paged_sealed_{family}_d{d}_{suffix}");
    let bind = |slot: usize, i: usize| enc.set_buffer(slot, ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());
    let mut dispatches = 1;
    let chosen = if sparse {
        let [h, blocks, k] = [params[1], params[3], params[11]].map(|n| n as usize);
        let alloc = |n: usize| -> Result<Arc<Storage>> {
            let bytes = h.checked_mul(n).and_then(|n| n.checked_mul(4))
                .filter(|&b| crate::alloc::bucket(b) <= ctx.max_buffer_length)
                .ok_or_else(|| Error::Unsupported("paged sparse KV routing exceeds Metal allocation limit".into()))?;
            Ok(Arc::new(Storage::alloc(bytes)?))
        };
        let keys = alloc(blocks)?;
        let chosen = alloc(k)?;
        let p = bytes([params[9], params[3], params[11], params[8], params[1], 0, 0, 0]);
        let score = ctx.pipeline("t1_tq4_paged_dyadic_score")?;
        super::super::sealed::ops::check_sealed_threads("t1_tq4_paged_dyadic_score", 128, score.max_total_threads_per_threadgroup())?;
        enc.set_pipeline(&score);
        bind(0, 14);
        bind(1, 15);
        bind(2, 1);
        enc.set_buffer(3, keys.buffer(), 0);
        enc.set_bytes(4, &p);
        bind(5, 1);
        bind(6, 1);
        enc.dispatch_threadgroups(MTLSize::x(h), MTLSize::x(128));
        let route = ctx.pipeline("t1_tq4_paged_dyadic_route")?;
        super::super::sealed::ops::check_sealed_threads("t1_tq4_paged_dyadic_route", 128, route.max_total_threads_per_threadgroup())?;
        enc.set_pipeline(&route);
        enc.set_buffer(0, keys.buffer(), 0);
        enc.set_buffer(1, chosen.buffer(), 0);
        enc.set_bytes(2, &p);
        enc.set_buffer(3, chosen.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::x(h), MTLSize::x(128));
        dispatches += 2;
        scratch.push(keys);
        Some(chosen)
    } else {
        None
    };
    let pso = ctx.pipeline(&name)?;
    super::super::sealed::ops::check_sealed_threads(&name, 128, pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for i in 0..14 {
        bind(i, i);
    }
    enc.set_buffer(14, out.buffer(), 0);
    let [tq, hkv, pages, layer, gqa, selected] = [params[0], params[1], params[3], params[4], params[8], params[11]];
    let tile = 128 / (d / 4);
    let tiles = (tq as usize * gqa as usize).div_ceil(tile);
    let rows = q.shape()[1];
    let read_pages = if sparse { selected } else { pages } as usize;
    // Use the contiguous sealed decode occupancy target and split bound.
    let budget = 256usize.div_ceil(tiles * hkv as usize).clamp(1, 64);
    let split_pages = read_pages.div_ceil(budget).max(1);
    let splits = if tq == 1 && read_pages != 0 { 1 + read_pages.div_ceil(split_pages) } else { 1 };
    let splits_u32 = crate::kvcache::u32_of(splits, "paged sealed splits")?;
    let split_pages_u32 = crate::kvcache::u32_of(split_pages, "paged sealed pages per split")?;
    let flags_idx = if sparse { 20 } else { 14 };
    let has_page_flags = inputs.len() > flags_idx;
    let mut dispatch_params = [0; 18];
    dispatch_params[..15].copy_from_slice(&params);
    dispatch_params[15..].copy_from_slice(&[splits_u32, split_pages_u32, u32::from(has_page_flags)]);
    enc.set_bytes(15, &bytes(dispatch_params));
    let split = if splits > 1 {
        let bytes = sealed_split_bytes(rows, splits, d, ctx.max_buffer_length)?;
        Some(Arc::new(Storage::alloc(bytes)?))
    } else {
        None
    };
    enc.set_buffer(21, split.as_deref().unwrap_or(out).buffer(), 0);
    if has_page_flags {
        bind(22, flags_idx);
    } else {
        bind(22, 1);
    }
    if let Some(chosen) = chosen {
        enc.set_buffer(16, chosen.buffer(), 0);
        for i in 0..4 {
            bind(17 + i, 16 + i);
        }
        scratch.push(chosen);
    }
    enc.dispatch_threadgroups(MTLSize::new(tiles, hkv as usize, splits), MTLSize::x(128));
    if let Some(partial) = split {
        let merge = sealed_merge_pipeline(ctx, d, q.dtype())?;
        let mut merge_params = [0; 19];
        merge_params[..4].copy_from_slice(&[hkv * gqa, tq, d as u32, hkv]);
        merge_params[6] = layer;
        merge_params[15] = splits_u32;
        encode_sealed_merge(enc, &merge, (&partial, out), (q, &ins[0]), &bytes(merge_params), rows);
        scratch.push(partial);
        dispatches += 1;
    }
    Ok(dispatches)
}

pub(crate) fn encode_metadata(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder), op: Prim,
    inputs: &[Array], ins: &[Arc<Storage>], out: &Storage,
) -> Result<usize> {
    let x = &inputs[0];
    let d = x.shape()[3];
    let (name, groups) = match op {
        Prim::PagedDyadicHeader => ("t1_tq4_paged_dyadic_header".to_owned(), d / 32),
        Prim::PagedDyadicSign => (format!("t1_tq4_paged_dyadic_sign_d{d}_{}", x.dtype().name()), x.size() / d),
        Prim::PagedDyadicFold { .. } => ("t1_tq4_paged_dyadic_fold".to_owned(), x.shape()[1]),
        _ => return Err(Error::Internal("expected paged dyadic metadata operation".into())),
    };
    let pso = ctx.pipeline(&name)?;
    super::super::sealed::ops::check_sealed_threads(&name, 128, pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    let bind = |slot: usize, i: usize| enc.set_buffer(slot, ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());
    bind(0, 0);
    match op {
        Prim::PagedDyadicHeader => {
            enc.set_buffer(1, out.buffer(), 0);
            let dims = [x.shape()[2] / 64, x.shape()[1], d, 0];
            enc.set_bytes(2, &metadata_dims(dims)?);
        }
        Prim::PagedDyadicSign => {
            enc.set_buffer(1, out.buffer(), 0);
            bind(2, 1);
        }
        Prim::PagedDyadicFold { start_block } => {
            bind(1, 1);
            bind(2, 2);
            enc.set_buffer(3, out.buffer(), 0);
            bind(5, 3);
            let dims = [inputs[2].size(), x.shape()[1], d / 2, start_block as usize];
            enc.set_bytes(4, &metadata_dims(dims)?);
        }
        _ => return Err(Error::Internal("expected paged dyadic metadata operation".into())),
    }
    let grid = if matches!(op, Prim::PagedDyadicHeader) { MTLSize::new(groups, x.shape()[1] * x.shape()[2] / 64, 1) }
        else { MTLSize::x(groups) };
    enc.dispatch_threadgroups(grid, MTLSize::x(128));
    Ok(1)
}

fn metadata_dims(dims: [usize; 4]) -> Result<Vec<u8>> {
    let [a, b, c, start] = dims.map(|n| crate::kvcache::u32_of(n, "paged dyadic metadata dimensions"));
    Ok(super::super::sealed::ops::bytes([a?, b?, c?, start?]))
}
