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

pub(crate) const INPUT_COUNT: usize = 16;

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
            self.sync_gpu(&committed, blocks)?;
        } else {
            self.sync_gpu(&rows, blocks)?;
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
        let route = match self.config.router_mode() {
            super::DyadicRouterMode::SimHash => {
                self.next_route(&q, prior, rows.k.blk_mean.shape()[2], params)?
            }
            super::DyadicRouterMode::Sub16 | super::DyadicRouterMode::Sub16Group4 => {
                self.next_route_sub16(&q, &rows, blocks, k, position, scale)?.0
            }
        };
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
        let block_moments = if drop_forest || blocks == 0 {
            Array::from_slice(&[0.0f32], &[1], Device::Gpu)?
        } else {
            self.block_moments_on_gpu(blocks)?
        };
        inputs.push(block_moments);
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

pub(super) const ATTEND_THREADS: usize = 128;

pub(super) const fn tile_splits(dim: usize, k: usize) -> (usize, usize) {
    let tile = match dim {
        512 => 1,
        256 => 2,
        _ => 4,
    };
    (tile, if k < 256 / tile { k + 1 } else { 256 / tile })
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
    let route_groups = inputs[13].shape()[0];
    let gqa = heads / hkv;
    if route_groups == 0 || !heads.is_multiple_of(route_groups) || !route_groups.is_multiple_of(hkv) {
        return Err(Error::Unsupported("dyadic route group count mismatch".into()));
    }
    let rgroup_size = heads / route_groups;
    let k = inputs[13].shape()[1] - HEADER;
    let (tile, splits) = tile_splits(dim, k);
    let block_moments_cap = inputs[15].shape().get(1).copied().unwrap_or(0);
    let bind = |i: usize| {
        enc.set_buffer(i, ins[i].buffer(), inputs[i].offset() * inputs[i].dtype().size());
    };
    let splits_u32 = u32_of(splits, "sealed splits")?;
    let rgroup_u32 = u32_of(rgroup_size, "dyadic route group size")?;
    if splits_u32 > u16::MAX as u32 || rgroup_u32 > u16::MAX as u32 {
        return Err(Error::Unsupported("dyadic splits or route group exceeds 16-bit pack".into()));
    }
    let splits_rgroup = splits_u32 | (rgroup_u32 << 16);
    let kb_vb = (p.k_width as u32) | ((p.v_width as u32) << 8);
    let params = ops::bytes([
        u32_of(gqa, "dyadic GQA group")?,
        p.offset, p.sealed, p.layer, p.scale, kb_vb,
        u32_of(capacities[0], "dyadic plane capacity")?,
        u32_of(capacities[1], "dyadic mean capacity")?,
        u32_of(k, "dyadic selected blocks")?,
        splits_rgroup,
        u32_of(block_moments_cap, "dyadic block moments capacity")?,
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
    enc.set_pipeline(&attend);
    for i in 0..15 {
        bind(i);
    }
    enc.set_buffer(15, out.buffer(), 0);
    enc.set_bytes(16, &params);
    enc.set_buffer(17, ins[15].buffer(), inputs[15].offset() * inputs[15].dtype().size());
    enc.set_buffer(18, split.as_ref().map_or(out, |(partial, _, _)| partial).buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new((heads / hkv).div_ceil(tile), hkv, splits), MTLSize::x(ATTEND_THREADS));
    if let Some((partial, merge, params)) = split {
        ops::encode_sealed_merge(enc, &merge, (&partial, out), (&inputs[0], &ins[0]), &params, heads);
        scratch.push(partial);
        dispatches += 1;
    }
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
