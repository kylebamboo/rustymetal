//! Slice 3 GPU `sub16` summary sync, cached per-block moments, and KV-head-shared `1:1` / `4:1` GQA routing.

use super::attention::Rows;
use super::metal_ops::tile_splits;
use super::moments::{DyadicSummaryNode, Moments};
use super::route_ops::{HEADER, THREADS};
use super::routing::{MAX_RECENT_BLOCKS, sketch};
use super::{DyadicLayerState, DyadicRouterMode};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::eval::NodeEncoder;
use crate::kvcache::tq4::sealed::{Attention, ops};
use crate::kvcache::tq4::u32_of;
use crate::{Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
use std::sync::Arc;

const SCORE_BLOCKS_PER_TG: usize = 64;

fn zeros_gpu(dtype: Dtype, shape: &[usize]) -> Result<Array> {
    Array::scalar(0.0, Device::Gpu)?
        .try_astype(dtype)?
        .try_broadcast_to(shape)?
        .try_contiguous()
}

pub(crate) const SUB16_ROUTE_INPUT_COUNT: usize = 5;
pub(crate) const SUB16_SYNC_INPUT_COUNT: usize = 7;

pub(super) fn sync_name(dim: usize, kv: Dtype) -> String {
    format!("t1_tq4_dyadic_sync_range_d{dim}_{}", kv.name())
}

pub(super) fn score_kv_name(dim: usize, q: Dtype) -> String {
    format!("t1_tq4_dyadic_score_sub16_kv_d{dim}_{}", q.name())
}

pub(super) fn res_lse_name(dim: usize, q: Dtype, kv: Dtype) -> String {
    format!("t1_tq4_dyadic_res_lse_d{dim}_{}", crate::kvcache::store::kernel_dt(q, kv))
}

pub(super) const POOL_LSE_NAME: &str = "t1_tq4_dyadic_pool_lse";

/// Resolve the number of query heads sharing one route list (`rgroup_size`).
///
/// Must divide `gqa` and be a multiple of `tile_splits(dim, _).0` so every threadgroup in
/// `t1_tq4_dyadic_attend` shares one route list without adding registers or SRAM.
pub(super) fn resolve_rgroup_size(mode: DyadicRouterMode, dim: usize, gqa: usize) -> usize {
    let tile = tile_splits(dim, 1).0;
    match mode {
        DyadicRouterMode::SimHash => gqa,
        DyadicRouterMode::Sub16 => {
            if gqa.is_multiple_of(tile) {
                tile
            } else {
                gqa
            }
        }
        DyadicRouterMode::Sub16Group4 => {
            let target = 4.max(tile);
            if gqa >= target && gqa.is_multiple_of(target) {
                target
            } else if gqa.is_multiple_of(tile) {
                tile
            } else {
                gqa
            }
        }
    }
}

fn append_blocks_gpu(
    slot: &mut Option<(usize, Array)>,
    src: &Array,
    dtype: Dtype,
    shape_tail: [usize; 2],
    hkv: usize,
    old_blocks: usize,
    added: usize,
) -> Result<()> {
    if added == 0 {
        return Ok(());
    }
    let new_blocks = old_blocks + added;
    let current = slot.take();
    let cap_ok = current
        .as_ref()
        .is_some_and(|(_, buf)| buf.shape()[1] >= new_blocks);
    let buf = if cap_ok {
        let Some((_, existing)) = current else {
            return Err(Error::Internal("missing dyadic GPU block buffer".into()));
        };
        Array::try_write_slice(&existing, src, 1, old_blocks)?
    } else {
        let next_cap = new_blocks.next_power_of_two().max(64);
        let mut grown = zeros_gpu(dtype, &[hkv, next_cap, shape_tail[0], shape_tail[1]])?;
        if let Some((_, existing)) = current
            && old_blocks > 0
        {
            let old_slice = existing.try_slice(1, 0, old_blocks)?;
            grown = Array::try_write_slice(&grown, &old_slice, 1, 0)?;
        }
        Array::try_write_slice(&grown, src, 1, old_blocks)?
    };
    crate::eval(&[&buf])?;
    *slot = Some((new_blocks, buf));
    Ok(())
}

impl DyadicLayerState {
    pub(super) fn rope_on_gpu(&mut self) -> Result<Array> {
        if let Some(rope) = &self.gpu_rope {
            return Ok(rope.clone());
        }
        let rope = Array::from_indices(&self.route_rope, &[2 * self.rope.dim()], Device::Gpu)?;
        self.gpu_rope = Some(rope.clone());
        Ok(rope)
    }

    pub(super) fn block_moments_on_gpu(&self, blocks: usize) -> Result<Array> {
        match &self.gpu_block_moments {
            Some((n, arr)) if *n >= blocks => Ok(arr.clone()),
            _ => Err(Error::Internal("dyadic gpu_block_moments not synchronized".into())),
        }
    }

    /// Synchronize sealed blocks `[first..blocks)` on GPU in a single pass, caching both the
    /// `F16` `4 × 16`-token post-RoPE key sub-means and the `F32` `(kmean, km2, vmean)` block
    /// moments on GPU while folding new blocks into the dyadic summary forest in `< 2 ms` on CPU.
    pub(super) fn sync_gpu(&mut self, rows: &Rows<'_>, blocks: usize) -> Result<()> {
        let old = self.sketches.blocks();
        if old > blocks {
            return Err(Error::InvalidArgument("dyadic sealed prefix moved backwards".into()));
        }
        let want_sub16 = self.config.router_mode() != DyadicRouterMode::SimHash;
        let sub16_old = self.gpu_sub16.as_ref().map_or(0, |(n, _)| *n);
        let bm_old = self.gpu_block_moments.as_ref().map_or(0, |(n, _)| *n);
        if old == blocks && bm_old == blocks && (!want_sub16 || sub16_old == blocks) {
            return Ok(());
        }
        let mut first = old.min(bm_old);
        if want_sub16 {
            first = first.min(sub16_old);
        }
        let num_blocks = blocks - first;
        if num_blocks == 0 {
            return Ok(());
        }
        let dim = self.rope.dim();
        let hkv = self.routes.len();
        let rope = self.rope_on_gpu()?;
        let params = Attention {
            scale: 1.0_f32.to_bits(),
            layer: self.layer,
            offset: u32_of(first, "dyadic sync first block")?,
            sealed: u32_of(num_blocks, "dyadic sync block count")?,
            fresh_start: 0,
            k_width: rows.k.width,
            v_width: rows.v.width,
            relative: false,
            gated: false,
            fast: true,
            rotary_half_plus_one: 0,
        };
        let sub16_words = hkv
            .checked_mul(num_blocks)
            .and_then(|n| n.checked_mul(2 * dim))
            .ok_or_else(|| Error::Unsupported("dyadic sub16 buffer size overflow".into()))?;
        let moments_words = hkv
            .checked_mul(num_blocks)
            .and_then(|n| n.checked_mul(3 * dim))
            .ok_or_else(|| Error::Unsupported("dyadic sync moments size overflow".into()))?;
        let total_words = sub16_words
            .checked_add(moments_words)
            .ok_or_else(|| Error::Unsupported("dyadic sync output size overflow".into()))?;
        let inputs = vec![
            rows.k.qs.try_contiguous()?,
            rows.k.meta.try_contiguous()?,
            rows.k.blk_mean.try_contiguous()?,
            rows.v.qs.try_contiguous()?,
            rows.v.meta.try_contiguous()?,
            rows.v.blk_mean.try_contiguous()?,
            rope,
        ];
        let packed = Array::op(
            Prim::KvSealedAttention(params),
            Dtype::U32,
            vec![total_words],
            Device::Gpu,
            inputs,
        )?;
        let sub16_new = packed.fast_bytes_view(Dtype::F16, vec![hkv, num_blocks, 4, dim], 0)?;
        let moments_new = packed.fast_bytes_view(Dtype::F32, vec![hkv, num_blocks, 3, dim], sub16_words)?;
        crate::eval(&[&packed])?;

        if want_sub16 && blocks > sub16_old {
            let need_append = blocks - sub16_old;
            let src = if first == sub16_old {
                sub16_new
            } else {
                sub16_new.try_slice(1, sub16_old - first, num_blocks)?.try_contiguous()?
            };
            append_blocks_gpu(&mut self.gpu_sub16, &src, Dtype::F16, [4, dim], hkv, sub16_old, need_append)?;
        }

        if blocks > bm_old {
            let need_append = blocks - bm_old;
            let src = if first == bm_old {
                moments_new.clone()
            } else {
                moments_new.try_slice(1, bm_old - first, num_blocks)?.try_contiguous()?
            };
            append_blocks_gpu(&mut self.gpu_block_moments, &src, Dtype::F32, [3, dim], hkv, bm_old, need_append)?;
        }

        if blocks > old {
            let moments_host = moments_new.to_vec()?;
            let stride = 3 * dim;
            for b in old..blocks {
                let rel_b = b - first;
                let center_pos = (SINK_ROWS + b * SEAL_ROWS) as f32 + 31.5;
                let mut heads = Vec::with_capacity(hkv);
                let mut words = Vec::with_capacity(hkv * dim.div_ceil(32));
                for h in 0..hkv {
                    let base = (h * num_blocks + rel_b) * stride;
                    let kmean = moments_host[base..base + dim].to_vec();
                    let km2 = moments_host[base + dim..base + 2 * dim].to_vec();
                    let vmean = moments_host[base + 2 * dim..base + 3 * dim].to_vec();
                    words.extend(sketch(&self.rope, &kmean));
                    heads.push(Moments {
                        mass: SEAL_ROWS,
                        position: center_pos,
                        key: kmean,
                        value: vmean,
                        key_m2: km2,
                    });
                }
                DyadicSummaryNode::push_block(&mut self.nodes, b, heads);
                self.sketches.append(&words);
            }
            self.gpu_moments = None;
            self.gpu_sketches = None;
            self.gpu_layout = None;
        }
        Ok(())
    }

    pub(super) fn next_route_sub16(
        &mut self,
        q_pre: &Array,
        rows: &Rows<'_>,
        blocks: usize,
        k: usize,
        position: u32,
        scale: f32,
    ) -> Result<(Array, usize)> {
        let hkv = self.routes.len();
        let hq = q_pre.shape()[1];
        let gqa = hq / hkv;
        let dim = self.rope.dim();
        let rgroup_size = resolve_rgroup_size(self.config.router_mode(), dim, gqa);
        let route_groups = hq / rgroup_size;
        if k > MAX_RECENT_BLOCKS && k < blocks {
            return Err(Error::Unsupported(
                "dyadic sub16 Metal router supports top_k <= 128 or top_k >= blocks".into(),
            ));
        }
        let sub16 = match &self.gpu_sub16 {
            Some((n, arr)) if *n >= blocks => arr.clone(),
            _ => zeros_gpu(Dtype::F16, &[hkv, 1, 4, dim])?,
        };
        let rope = self.rope_on_gpu()?;
        let params = Attention {
            scale: scale.to_bits(),
            layer: self.layer,
            offset: position,
            sealed: u32_of(blocks, "dyadic sub16 blocks")?,
            fresh_start: u32_of(rows.k.tail_len, "dyadic sub16 tail len")?,
            k_width: rows.k.width,
            v_width: rows.v.width,
            relative: false,
            gated: false,
            fast: true,
            rotary_half_plus_one: 0,
        };
        let route = Array::op(
            Prim::KvSealedAttention(params),
            Dtype::U32,
            vec![route_groups, HEADER + k],
            Device::Gpu,
            vec![
                q_pre.clone(),
                sub16,
                rows.k.sinks.try_contiguous()?,
                rows.k.tail.try_contiguous()?,
                rope,
            ],
        )?;
        Ok((route, rgroup_size))
    }
}

pub(in crate::kvcache::tq4) fn encode_sync(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    p: Attention,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let (kq, means_k) = (&inputs[0], &inputs[2]);
    let hkv = kq.shape()[1];
    let dim = means_k.shape()[3];
    let num_blocks = p.sealed as usize;
    let first_block = p.offset as usize;
    let kv_dt = inputs[1].dtype();
    let name = sync_name(dim, kv_dt);
    let pso = ctx.pipeline(&name)?;
    let threads = dim / 4;
    ops::check_sealed_threads(&name, threads, pso.max_total_threads_per_threadgroup())?;
    let sub16_bytes = hkv * num_blocks * 4 * dim * 2;
    let params = ops::bytes([
        u32_of(first_block, "sync first block")?,
        u32_of(num_blocks, "sync block count")?,
        p.layer,
        p.k_width as u32,
        p.v_width as u32,
        u32_of(kq.shape()[2], "sync plane capacity")?,
        u32_of(means_k.shape()[2], "sync mean capacity")?,
    ]);
    enc.set_pipeline(&pso);
    for (i, (a, s)) in inputs.iter().zip(ins).enumerate() {
        enc.set_buffer(i, s.buffer(), a.offset() * a.dtype().size());
    }
    enc.set_buffer(7, out.buffer(), 0);
    enc.set_buffer(8, out.buffer(), sub16_bytes);
    enc.set_bytes(9, &params);
    enc.dispatch_threadgroups(MTLSize::new(hkv, num_blocks, 1), MTLSize::x(threads));
    Ok(1)
}

pub(in crate::kvcache::tq4) fn encode_route(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    p: Attention,
    (node, inputs): (&Array, &[Array]),
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let (q_pre, sub16, ksinks, ktail, rope) = (&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4]);
    let hq = q_pre.shape()[1];
    let dim = q_pre.shape()[3];
    let hkv = sub16.shape()[0];
    let capacity = sub16.shape()[1];
    let gqa = hq / hkv;
    let route_groups = node.shape()[0];
    let rgroup_size = hq / route_groups;
    let blocks = p.sealed as usize;
    let k = node.shape()[1] - HEADER;
    let pool_pso = ctx.pipeline(POOL_LSE_NAME)?;
    ops::check_sealed_threads(POOL_LSE_NAME, THREADS, pool_pso.max_total_threads_per_threadgroup())?;
    let pool_params = ops::bytes([
        u32_of(hq, "sub16 hq")?,
        p.sealed,
        u32_of(k, "sub16 k")?,
        u32_of(rgroup_size, "sub16 rgroup_size")?,
    ]);
    if k == blocks {
        enc.set_pipeline(&pool_pso);
        enc.set_buffer(0, out.buffer(), 0);
        enc.set_buffer(1, out.buffer(), 0);
        enc.set_buffer(2, out.buffer(), 0);
        enc.set_bytes(3, &pool_params);
        enc.dispatch_threadgroups(MTLSize::x(route_groups), MTLSize::x(THREADS));
        return Ok(1);
    }

    let route_params = ops::bytes([
        u32_of(gqa, "sub16 gqa")?,
        p.sealed,
        u32_of(capacity, "sub16 capacity")?,
        u32_of(k, "sub16 k")?,
        p.offset,
        u32_of(rgroup_size, "sub16 rgroup_size")?,
        p.fresh_start,
        p.scale,
    ]);
    let scores_bytes = hq
        .checked_mul(blocks)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Error::Unsupported("sub16 score scratch overflow".into()))?;
    let scores_buf = Arc::new(Storage::alloc(scores_bytes)?);
    let score_name = score_kv_name(dim, q_pre.dtype());
    let score_pso = ctx.pipeline(&score_name)?;
    ops::check_sealed_threads(&score_name, THREADS, score_pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&score_pso);
    enc.set_buffer(0, ins[0].buffer(), q_pre.offset() * q_pre.dtype().size());
    enc.set_buffer(1, ins[1].buffer(), sub16.offset() * sub16.dtype().size());
    enc.set_buffer(2, ins[4].buffer(), rope.offset() * rope.dtype().size());
    enc.set_buffer(3, scores_buf.buffer(), 0);
    enc.set_bytes(4, &route_params);
    enc.dispatch_threadgroups(
        MTLSize::new(hkv, blocks.div_ceil(SCORE_BLOCKS_PER_TG), 1),
        MTLSize::x(THREADS),
    );
    let mut dispatches = 1;

    let lse_buf = if rgroup_size > 1 {
        let lse_bytes = hq
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| Error::Unsupported("sub16 lse scratch overflow".into()))?;
        let lse_buf = Arc::new(Storage::alloc(lse_bytes)?);
        let lse_name = res_lse_name(dim, q_pre.dtype(), ksinks.dtype());
        let lse_pso = ctx.pipeline(&lse_name)?;
        ops::check_sealed_threads(&lse_name, THREADS, lse_pso.max_total_threads_per_threadgroup())?;
        enc.set_pipeline(&lse_pso);
        enc.set_buffer(0, ins[0].buffer(), q_pre.offset() * q_pre.dtype().size());
        enc.set_buffer(1, ins[2].buffer(), ksinks.offset() * ksinks.dtype().size());
        enc.set_buffer(2, ins[3].buffer(), ktail.offset() * ktail.dtype().size());
        enc.set_buffer(3, ins[4].buffer(), rope.offset() * rope.dtype().size());
        enc.set_buffer(4, scores_buf.buffer(), 0);
        enc.set_buffer(5, lse_buf.buffer(), 0);
        enc.set_bytes(6, &route_params);
        enc.dispatch_threadgroups(MTLSize::x(hq), MTLSize::x(THREADS));
        dispatches += 1;
        Some(lse_buf)
    } else {
        None
    };

    enc.set_pipeline(&pool_pso);
    enc.set_buffer(0, scores_buf.buffer(), 0);
    enc.set_buffer(1, lse_buf.as_deref().unwrap_or(&scores_buf).buffer(), 0);
    enc.set_buffer(2, out.buffer(), 0);
    enc.set_bytes(3, &pool_params);
    enc.dispatch_threadgroups(MTLSize::x(route_groups), MTLSize::x(THREADS));
    dispatches += 1;

    scratch.push(scores_buf);
    scratch.extend(lse_buf);
    Ok(dispatches)
}
