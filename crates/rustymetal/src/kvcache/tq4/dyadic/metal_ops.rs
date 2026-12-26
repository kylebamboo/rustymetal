use super::attention::Rows;
use super::{DyadicLayerState, check_scale, routing::sketch};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::NodeEncoder;
use crate::kvcache::tq4::{KvPlane, sealed::Attention, u32_of};
use crate::{Device, Dtype, Error, ExecMode, Result};
use kernels::metal::MTLSize;
use reference::tq4::SEAL_ROWS;
use std::sync::Arc;

pub(in crate::kvcache::tq4) const INPUT_COUNT: usize = 15;

impl DyadicLayerState {
    /// Run a single Fast Metal decode row over committed GPU sealed KV.
    ///
    /// Queries are pre-RoPE in GQA head order. The state belongs to one append-only
    /// sequence and layer, just as for the CPU reference. Routing and forest updates
    /// happen on the host, and Metal consumes only the selected IDs and active nodes.
    pub fn try_decode_metal(
        &mut self,
        planes: (&KvPlane, &KvPlane),
        query: &Array,
        position: u32,
        scale: f32,
        mode: ExecMode,
    ) -> Result<Array> {
        self.decode_metal(planes, query, position, scale, mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_metal(
        &mut self,
        planes: (&KvPlane, &KvPlane),
        query: &Array,
        position: u32,
        scale: f32,
        mode: ExecMode,
        committed: Option<(&KvPlane, &KvPlane)>,
    ) -> Result<Array> {
        check_dyadic_mode(mode == ExecMode::Fast)?;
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
        let mut post = q.to_vec()?;
        let blocks = rows.k.sealed_len / SEAL_ROWS;
        check_node_count(blocks)?;
        if blocks > self.sketches.blocks() {
            self.gpu_moments = None;
        }
        if let Some((k, v)) = committed {
            let committed = Rows::new(self, k, v, position as usize, Device::Gpu)?;
            self.sync(&committed, blocks, false)?;
        } else {
            self.sync(&rows, blocks, false)?;
        }
        let k = self.config.top_k.min(blocks);
        let selected: Vec<_> = post
            .chunks_exact(dim * (heads / hkv))
            .enumerate()
            .map(|(head, grouped)| {
                let signs: Vec<_> = grouped.chunks_exact(dim).map(|row| sketch(&self.rope, row)).collect();
                self.routes[head].select(&self.sketches, head, &signs, dim, k)
            })
            .collect();
        for row in post.chunks_exact_mut(dim) {
            self.rope.rotate(row, position as f32);
        }

        let mut route = Vec::with_capacity(self.route_rope.len() + 2 * self.nodes.len() + hkv * k);
        route.extend_from_slice(&self.route_rope);
        for node in &self.nodes {
            route.extend([u32_of(node.start, "dyadic node start")?, u32_of(node.blocks, "dyadic node blocks")?]);
        }
        for &block in selected.iter().flatten() {
            route.push(u32_of(block, "dyadic selected block")?);
        }

        let layout = [
            u32_of(self.nodes.len(), "dyadic nodes")?,
            u32_of(k, "dyadic selected blocks")?,
            self.config.delta_max().to_bits(),
        ];
        // Keep the sealed plane binding order, followed by sparse-only operands.
        let mut inputs = vec![q];
        for p in rows.k.arrays().into_iter().chain(rows.v.arrays()) {
            inputs.push(p.try_contiguous()?);
        }
        inputs.push(Array::from_slice(&post, query.shape(), Device::Gpu)?);
        inputs.push(Array::from_indices(&layout, &[layout.len()], Device::Gpu)?);
        inputs.push(Array::from_indices(&route, &[route.len()], Device::Gpu)?);
        inputs.push(self.moments_on_gpu(blocks)?);
        let params = Attention {
            scale: scale.to_bits(),
            layer: self.layer,
            offset: position,
            sealed: u32_of(rows.k.sealed_len, "dyadic sealed rows")?,
            fresh_start: 0,
            k_width: rows.k.width,
            v_width: rows.v.width,
            relative: false,
            gated: false,
            fast: true,
        };
        let out =
            Array::op(Prim::KvSealedAttention(params), query.dtype(), query.shape().to_vec(), Device::Gpu, inputs)?;
        // The explicit API completes the command. Model forward returns its
        // pending result under the enclosing graph-undo transaction.
        if committed.is_none() {
            out.eval()?;
        }
        for (state, ids) in self.routes.iter_mut().zip(&selected) {
            state.record(ids, blocks);
        }
        Ok(out)
    }

    fn moments_on_gpu(&mut self, blocks: usize) -> Result<Array> {
        if let Some((cached_blocks, moments)) = &self.gpu_moments
            && *cached_blocks == blocks
        {
            return Ok(moments.clone());
        }
        let mut moments = Vec::new();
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
    format!("t1_tq4_dyadic_d{dim}_{}", crate::kvcache::store::kernel_dt(q, kv))
}

pub(super) const fn threads(dim: usize) -> usize {
    dim / 2
}

pub(in crate::kvcache::tq4) fn encode(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    p: Attention,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    capacities: [usize; 2],
) -> Result<usize> {
    check_dyadic_mode(p.fast)?;
    let dim = inputs[0].shape()[3];
    let heads = inputs[0].shape()[1];
    let hkv = inputs[1].shape()[1];
    let name = pipeline_name(dim, inputs[0].dtype(), inputs[1].dtype());
    let threads = threads(dim);
    let pso = ctx.pipeline(&name)?;
    super::super::sealed::ops::check_sealed_threads(&name, threads, pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (i, (x, storage)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, storage.buffer(), x.offset() * x.dtype().size());
    }
    enc.set_buffer(INPUT_COUNT, out.buffer(), 0);
    let params = [
        u32_of(heads / hkv, "dyadic GQA group")?,
        p.offset,
        p.sealed,
        p.layer,
        p.scale,
        p.k_width as u32,
        p.v_width as u32,
        u32_of(capacities[0], "dyadic plane capacity")?,
        u32_of(capacities[1], "dyadic mean capacity")?,
    ];
    enc.set_bytes(INPUT_COUNT + 1, &params.into_iter().flat_map(u32::to_ne_bytes).collect::<Vec<_>>());
    enc.dispatch_threadgroups(MTLSize::x(heads), MTLSize::x(threads));
    Ok(1)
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
