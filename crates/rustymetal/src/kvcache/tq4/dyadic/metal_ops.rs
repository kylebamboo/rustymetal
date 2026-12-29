use super::attention::Rows;
use super::{DyadicLayerState, check_scale, route_ops::HEADER};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::NodeEncoder;
use crate::kvcache::tq4::{KvPlane, sealed::{Attention, ops}, u32_of};
use crate::{Device, Dtype, Error, ExecMode, Result};
use kernels::metal::MTLSize;
use reference::tq4::SEAL_ROWS;
use std::sync::Arc;

pub(crate) const INPUT_COUNT: usize = 15;

impl DyadicLayerState {
    /// Run a single Fast Metal decode row over committed GPU sealed KV.
    ///
    /// Queries are pre-RoPE in GQA head order. The state belongs to one append-only
    /// sequence and layer, just as for the CPU reference. The forest updates from
    /// committed planes before Metal routes and attends the query.
    pub fn try_decode_metal(
        &mut self,
        planes: (&KvPlane, &KvPlane),
        query: &Array,
        position: u32,
        scale: f32,
        mode: ExecMode,
    ) -> Result<Array> {
        check_dyadic_mode(mode == ExecMode::Fast)?;
        let prior = self.route_gpu.clone();
        let (out, route) =
            self.decode_metal(planes, query, (position, scale), None, prior.as_ref())?;
        out.eval()?;
        self.route_gpu = Some(route);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_metal(
        &mut self,
        planes: (&KvPlane, &KvPlane),
        query: &Array,
        (position, scale): (u32, f32),
        committed: Option<(&KvPlane, &KvPlane)>,
        prior: Option<&Array>,
    ) -> Result<(Array, Array)> {
        check_scale(scale)?;
        if self.config.top_k == 0 {
            return Err(Error::InvalidArgument("dyadic sparse top_k must be >= 1".into()));
        }
        let rows = Rows::new(self, planes.0, planes.1, position as usize + 1, Device::Gpu)?;
        self.rope.check_position(position)?;
        let dim = self.rope.dim();
        let hkv = self.routes.len();
        let &[1, heads, 1, d] = query.shape() else {
            return Err(Error::InvalidArgument("dyadic Metal decode requires [1, H, 1, D] GPU queries".into()));
        };
        if d != dim
            || heads == 0
            || !heads.is_multiple_of(hkv)
            || query.device() != Device::Gpu
            || !crate::kvcache::store::kv_dtype_ok(query.dtype(), rows.k.sinks.dtype())
        {
            return Err(Error::InvalidArgument("dyadic Metal decode requires [1, H, 1, D] GPU queries".into()));
        }
        let q = query.try_contiguous()?;
        let blocks = rows.k.sealed_len / SEAL_ROWS;
        check_node_count(blocks)?;
        if blocks > self.sketches.blocks() {
            self.gpu_moments = None;
            self.gpu_sketches = None;
        }
        if let Some((k, v)) = committed {
            let committed = Rows::new(self, k, v, position as usize, Device::Gpu)?;
            self.sync(&committed, blocks, false)?;
        } else {
            self.sync(&rows, blocks, false)?;
        }
        let k = self.config.top_k.min(blocks);
        let mut params = Attention {
            scale: scale.to_bits(),
            layer: self.layer,
            offset: position,
            sealed: u32_of(blocks, "dyadic sealed rows")?,
            fresh_start: 0,
            k_width: rows.k.width,
            v_width: rows.v.width,
            relative: false,
            gated: false,
            fast: true,
            rotary_half_plus_one: 0,
        };
        let route = self.next_route(&q, prior, rows.k.blk_mean.shape()[2], params)?;
        params.sealed = u32_of(rows.k.sealed_len, "dyadic sealed rows")?;
        let out = self.encode_attend_with_route(&rows, q, route.clone(), blocks, k, params, false)?;
        Ok((out, route))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_attend_with_route(
        &mut self,
        rows: &Rows<'_>,
        q: Array,
        route: Array,
        blocks: usize,
        k: usize,
        params: Attention,
        drop_forest: bool,
    ) -> Result<Array> {
        let dim = self.rope.dim();
        let rope = match &self.gpu_rope {
            Some(rope) => rope.clone(),
            None => {
                let rope = Array::from_indices(&self.route_rope, &[2 * dim], Device::Gpu)?;
                self.gpu_rope = Some(rope.clone());
                rope
            }
        };
        let query_dtype = q.dtype();
        let query_shape = q.shape().to_vec();
        // Keep the sealed plane binding order, followed by sparse-only operands.
        let mut inputs = vec![q];
        for p in rows.k.arrays().into_iter().chain(rows.v.arrays()) {
            inputs.push(p.try_contiguous()?);
        }
        inputs.push(rope);
        let layout = if drop_forest {
            let empty = [
                0u32,
                u32_of(k, "dyadic selected blocks")?,
                self.config.delta_max().to_bits(),
                self.config.delta_mode() as u32,
                self.config.tau_mass().to_bits(),
            ];
            Array::from_indices(&empty, &[empty.len()], Device::Gpu)?
        } else {
            self.layout_on_gpu(blocks, k)?
        };
        inputs.push(layout);
        inputs.push(route);
        let moments = if drop_forest {
            Array::from_slice(&[0.0f32], &[1], Device::Gpu)?
        } else {
            self.moments_on_gpu(blocks)?
        };
        inputs.push(moments);
        Array::op(
            Prim::KvSealedAttention(params),
            query_dtype,
            query_shape,
            Device::Gpu,
            inputs,
        )
    }

    fn layout_on_gpu(&mut self, blocks: usize, k: usize) -> Result<Array> {
        if let Some((cached, layout)) = &self.gpu_layout
            && *cached == blocks
        {
            return Ok(layout.clone());
        }
        let mut layout = Vec::with_capacity(5 + 2 * self.nodes.len());
        layout.extend([
            u32_of(self.nodes.len(), "dyadic nodes")?,
            u32_of(k, "dyadic selected blocks")?,
            self.config.delta_max().to_bits(),
            self.config.delta_mode() as u32,
            self.config.tau_mass().to_bits(),
        ]);
        for node in &self.nodes {
            layout.extend([
                u32_of(node.start, "dyadic node start")?,
                u32_of(node.blocks, "dyadic node blocks")?,
            ]);
        }
        let array = Array::from_indices(&layout, &[layout.len()], Device::Gpu)?;
        self.gpu_layout = Some((blocks, array.clone()));
        Ok(array)
    }

    fn moments_on_gpu(&mut self, blocks: usize) -> Result<Array> {
        if let Some((cached_blocks, moments)) = &self.gpu_moments
            && *cached_blocks == blocks
        {
            return Ok(moments.clone());
        }
        let mut moments =
            Vec::with_capacity(self.routes.len() * self.nodes.len() * (1 + 3 * self.rope.dim()));
        for head in 0..self.routes.len() {
            for node in &self.nodes {
                let m = &node.heads[head];
                moments.push(m.position);
                moments.extend_from_slice(&m.key);
                moments.extend_from_slice(&m.value);
                moments.extend_from_slice(&m.key_m2);
            }
        }
        if moments.is_empty() {
            moments.push(0.0);
        }
        let array = Array::from_slice(&moments, &[moments.len()], Device::Gpu)?;
        self.gpu_moments = Some((blocks, array.clone()));
        Ok(array)
    }
}

pub(super) fn pipeline_name(dim: usize, q: Dtype, kv: Dtype) -> String {
    format!("t1_tq4_dyadic_attend_d{dim}_{}", crate::kvcache::store::kernel_dt(q, kv))
}

pub(super) fn moments_name(dim: usize, kv: Dtype) -> String {
    format!("t1_tq4_dyadic_block_moments_d{dim}_{}", kv.name())
}

pub(super) const ATTEND_THREADS: usize = 128;

pub(super) const fn tile_splits(dim: usize, k: usize) -> (usize, usize) {
    let tile = match dim {
        512 => 1,
        256 => 2,
        _ => 4,
    };
    (tile, if k < 256 / tile { k + 1 } else { 256 / tile })
}

pub(super) fn block_moments_bytes(
    hkv: usize, k: usize, blocks: usize, d: usize, max_bytes: usize,
) -> Result<usize> {
    if k == blocks {
        return Ok(0);
    }
    hkv.checked_mul(k)
        .and_then(|n| n.checked_mul(d))
        .and_then(|n| n.checked_mul(3 * size_of::<f32>()))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(|| Error::Unsupported("dyadic block-moments scratch exceeds Metal allocation limit".into()))
}

pub(in crate::kvcache::tq4) fn encode(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    p: Attention,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    capacities: [usize; 2],
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    check_dyadic_mode(p.fast)?;
    let (dim, heads, hkv) = (inputs[0].shape()[3], inputs[0].shape()[1], inputs[1].shape()[1]);
    let k = inputs[13].shape()[1] - HEADER;
    let (tile, splits) = tile_splits(dim, k);
    let nodes_empty = inputs[12].shape() == [5];
    let moments_bytes = if nodes_empty {
        0
    } else {
        block_moments_bytes(hkv, k, p.sealed as usize / SEAL_ROWS, dim, ctx.max_buffer_length)?
    };
    let bind = |i: usize| {
        enc.set_buffer(i, ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());
    };
    let params = ops::bytes([
        u32_of(heads / hkv, "dyadic GQA group")?,
        p.offset, p.sealed, p.layer, p.scale, p.k_width as u32, p.v_width as u32,
        u32_of(capacities[0], "dyadic plane capacity")?,
        u32_of(capacities[1], "dyadic mean capacity")?,
        u32_of(k, "dyadic selected blocks")?,
        u32_of(splits, "sealed splits")?,
    ]);
    let name = pipeline_name(dim, inputs[0].dtype(), inputs[1].dtype());
    let attend = ctx.pipeline(&name)?;
    ops::check_sealed_threads(&name, ATTEND_THREADS, attend.max_total_threads_per_threadgroup())?;
    let split = if splits > 1 {
        let bytes = ops::sealed_split_bytes(heads, splits, dim, ctx.max_buffer_length)?;
        let partial = Arc::new(Storage::alloc(bytes)?);
        let merge = ops::sealed_merge_pipeline(ctx, dim, inputs[0].dtype())?;
        // The sealed merge also reads the shared-plane selector, which is zero for dyadic.
        let params = ops::bytes([
            u32_of(heads, "heads")?, 1, u32_of(dim, "head dim")?, u32_of(hkv, "kv heads")?,
            p.offset, p.sealed, p.layer, p.scale, p.k_width as u32, p.v_width as u32,
            0, 0, 0, 0, 0, u32_of(splits, "sealed splits")?, 0, 0, 0,
        ]);
        Some((partial, merge, params))
    } else {
        None
    };
    let mut dispatches = 1;
    let moments = if moments_bytes == 0 {
        None
    } else {
        let name = moments_name(dim, inputs[1].dtype());
        let pipeline = ctx.pipeline(&name)?;
        let threads = dim / 4;
        ops::check_sealed_threads(&name, threads, pipeline.max_total_threads_per_threadgroup())?;
        let moments = Arc::new(Storage::alloc(moments_bytes)?);
        enc.set_pipeline(&pipeline);
        for i in [2, 3, 4, 7, 8, 9, 11, 13] {
            bind(i);
        }
        enc.set_bytes(16, &params);
        enc.set_buffer(17, moments.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(hkv, k, 1), MTLSize::x(threads));
        dispatches += 1;
        Some(moments)
    };
    enc.set_pipeline(&attend);
    for i in 0..INPUT_COUNT {
        bind(i);
    }
    enc.set_buffer(15, out.buffer(), 0);
    enc.set_bytes(16, &params);
    enc.set_buffer(17, moments.as_deref().unwrap_or(ins[14].as_ref()).buffer(), 0);
    enc.set_buffer(18, split.as_ref().map_or(out, |(partial, _, _)| partial).buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new((heads / hkv).div_ceil(tile), hkv, splits), MTLSize::x(ATTEND_THREADS));
    if let Some((partial, merge, params)) = split {
        ops::encode_sealed_merge(enc, &merge, (&partial, out), (&inputs[0], &ins[0]), &params, heads);
        scratch.push(partial);
        dispatches += 1;
    }
    scratch.extend(moments);
    Ok(dispatches)
}

pub(super) fn check_dyadic_mode(fast: bool) -> Result<()> {
    if !fast {
        return Err(Error::Unsupported("dyadic sparse attention requires Fast execution".into()));
    }
    Ok(())
}

pub(super) fn check_node_count(blocks: usize) -> Result<()> {
    if blocks.count_ones() > 17 {
        return Err(Error::Unsupported("dyadic Metal decode supports at most 17 summary nodes".into()));
    }
    Ok(())
}
