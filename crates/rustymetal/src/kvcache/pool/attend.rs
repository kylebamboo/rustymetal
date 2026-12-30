//! Paged KV attention dispatch over [`PagedSeqView`]s (with explicit [`ExecMode`]) and
//! page-bucketed memory accounting (`bucketed_bytes` / `estimate_bucketed_bytes`).

use super::super::pool_alloc::lock_alloc;
use super::super::{KV_PREFILL_SCRATCH, KvCacheConfig, KvPlane, KvQuant};
use super::{PagedKvPool, PagedSeq, PagedSeqView};
use crate::{Array, AttnImpl, Dtype, Error, ExecMode, Result};
use std::sync::Arc;

fn plane_bucketed_bytes(p: &KvPlane) -> usize {
    let one = |a: &Array| crate::alloc::bucket(a.size().saturating_mul(a.dtype().size()));
    match p {
        KvPlane::Single(a) => one(a),
        KvPlane::Tq4 { qs, meta } => one(qs).saturating_add(one(meta)),
        KvPlane::Sealed(s) => s.arrays().into_iter().map(one).fold(0, usize::saturating_add),
    }
}

fn paged_scratch_allowance(
    num_blocks: usize,
    hkv: usize,
    block_size: usize,
    head_dim: usize,
    dtype: Dtype,
    has_tq4_boundary_q8: bool,
    has_tq4: bool,
) -> usize {
    let max_tokens = num_blocks.saturating_mul(block_size);
    let score_raw = hkv.saturating_mul(max_tokens).saturating_mul(dtype.size()).min(KV_PREFILL_SCRATCH);
    let score_scratch = crate::alloc::bucket(score_raw);
    let boundary_gather_temp = if has_tq4_boundary_q8 {
        let rw = KvQuant::Q8.row_words(head_dim, dtype);
        let side = crate::alloc::bucket(
            hkv.saturating_mul(max_tokens).saturating_mul(rw).saturating_mul(Dtype::U32.size()),
        );
        side.saturating_mul(2)
    } else {
        0
    };
    let prefill = if has_tq4 { KV_PREFILL_SCRATCH } else { 0 };
    score_scratch.saturating_add(boundary_gather_temp).saturating_add(prefill)
}

impl PagedKvPool {
    /// All live sealed pages retain their GPU cells and V-width flags through attention.
    pub(crate) fn has_full_sealed_gpu_backing(&self) -> bool { self.full_sealed_gpu_backing }

    #[cfg(test)]
    pub(crate) fn set_full_sealed_gpu_backing_for_test(&mut self, backed: bool) {
        self.full_sealed_gpu_backing = backed;
    }

    /// Single-sequence paged attention with explicit [`ExecMode`] (guards T1 TQ4 flash decode on
    /// `ExecMode::Fast`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_attention_layer_with_mode(
        &self,
        layer: usize,
        seq: &PagedSeq,
        q: &Array,
        scale: f32,
        offset: u32,
        attn: AttnImpl,
        exec_mode: ExecMode,
    ) -> Result<Array> {
        self.try_attention_layer_batch_with_mode(layer, &[seq], q, scale, &[offset], attn, exec_mode)
    }

    /// Batched paged attention with explicit [`ExecMode`] (guards T1 TQ4 flash decode on
    /// `ExecMode::Fast`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_attention_layer_batch_with_mode(
        &self,
        layer: usize,
        seqs: &[&PagedSeq],
        q: &Array,
        scale: f32,
        offsets: &[u32],
        attn: AttnImpl,
        exec_mode: ExecMode,
    ) -> Result<Array> {
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        for seq in seqs {
            if !Arc::ptr_eq(&seq.alloc, &self.alloc) {
                return Err(Error::InvalidArgument("PagedKvPool: sequence belongs to a different pool".into()));
            }
        }
        if self.sealed.is_some() {
            return Err(Error::Unsupported("paged sealed KV attention requires PagedBatchWriteTx".into()));
        }
        let views: Vec<PagedSeqView<'_>> = seqs.iter().map(|s| s.as_view()).collect();
        self.attend_planes_with_views(
            layer,
            &self.k_pool[layer],
            &self.v_pool[layer],
            &views,
            q,
            scale,
            offsets,
            attn,
            exec_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_planes_with_views(
        &self,
        layer: usize,
        k_plane: &KvPlane,
        v_plane: &KvPlane,
        views: &[PagedSeqView<'_>],
        q: &Array,
        scale: f32,
        offsets: &[u32],
        attn: AttnImpl,
        exec_mode: ExecMode,
    ) -> Result<Array> {
        let fast = exec_mode == ExecMode::Fast && q.device() == crate::Device::Gpu;
        if attn == AttnImpl::Flash && self.head_dim > crate::flash::MAX_D {
            return Err(Error::Unsupported(format!(
                "paged_kv: --attn flash requires head_dim <= 512 (got {})",
                self.head_dim
            )));
        }
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        if views.is_empty() || views.len() != offsets.len() {
            return Err(Error::InvalidArgument(
                "paged_kv: seqs and offsets must be non-empty and equal length".into(),
            ));
        }
        let bs = self.block_size;
        let num_blocks = self.num_blocks();
        let alloc = lock_alloc(&self.alloc);
        let mut max_blocks = 0usize;
        for (s, view) in views.iter().enumerate() {
            if view.len > view.blocks.len().saturating_mul(bs) {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: seq.len {} exceeds blocks*block_size {}",
                    view.len,
                    view.blocks.len() * bs
                )));
            }
            let n_blks = view.len.div_ceil(bs);
            for (bi, &phys) in view.blocks[..n_blks].iter().enumerate() {
                if (phys as usize) >= num_blocks {
                    return Err(Error::InvalidArgument(format!(
                        "PagedAttention: block_table[{s}][{bi}] = {phys} out of bounds (num_blocks={num_blocks})"
                    )));
                }
                if alloc.refcount(phys) == 0 {
                    return Err(Error::InvalidArgument(format!(
                        "PagedAttention: block_table[{s}][{bi}] = {phys} is freed (refcount=0)"
                    )));
                }
            }
            max_blocks = max_blocks.max(n_blks);
        }
        drop(alloc);

        let b = views.len();
        let max_blocks_padded = max_blocks.max(1);
        let mut bt_host = vec![0u32; b * max_blocks_padded];
        let mut sl_host = Vec::with_capacity(b);
        for (s, view) in views.iter().enumerate() {
            let n_blks = view.len.div_ceil(bs);
            bt_host[s * max_blocks_padded..s * max_blocks_padded + n_blks]
                .copy_from_slice(&view.blocks[..n_blks]);
            let sl = u32::try_from(view.len)
                .map_err(|_| Error::InvalidArgument(format!("paged_kv: seq.len {} exceeds u32::MAX", view.len)))?;
            sl_host.push(sl);
        }
        let block_table = Array::from_indices(&bt_host, &[b, max_blocks_padded], self.device)?;
        let seq_lens = Array::from_indices(&sl_host, &[b], self.device)?;
        let offsets_arr = Array::from_indices(offsets, &[b], self.device)?;
        if self.quant.is_some() {
            if q.dtype() != self.dtype {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: query dtype {:?} does not match quantised pool dtype {:?}",
                    q.dtype(),
                    self.dtype
                )));
            }
            return super::super::tq4::paged_attention_layer_tq4(
                layer,
                k_plane,
                v_plane,
                q,
                &block_table,
                &seq_lens,
                &offsets_arr,
                scale,
                bs,
                attn,
                exec_mode,
                views,
                offsets,
                num_blocks,
            );
        }
        let (Some(kp), Some(vp)) = (k_plane.as_single(), v_plane.as_single()) else {
            return Err(Error::Internal("dense PagedKvPool has non-single plane".into()));
        };
        match (fast, attn) {
            (true, _) => Array::try_fast_kv_attention_paged_with(
                q, kp, vp, &block_table, &seq_lens, &offsets_arr, scale, bs, attn == AttnImpl::Flash,
            ),
            (false, AttnImpl::Flash) => {
                Array::try_flash_attention_paged(q, kp, vp, &block_table, &seq_lens, &offsets_arr, scale, bs)
            }
            (false, AttnImpl::Exact) => {
                Array::try_kv_attention_paged(q, kp, vp, &block_table, &seq_lens, &offsets_arr, scale, bs)
            }
        }
    }

    /// Page-bucketed (`alloc::bucket`, 16 KiB-rounded) memory footprint across all `2*L` (dense)
    /// or `3*L`/`4*L` (TQ4) backing pool buffers plus score scratch and TQ4 boundary Q8 gather
    /// temporary allowance.
    pub fn bucketed_bytes(&self) -> usize {
        if let Some(sealed) = &self.sealed {
            return sealed.bytes();
        }
        let planes: usize = self
            .k_pool
            .iter()
            .zip(&self.v_pool)
            .map(|(k, v)| plane_bucketed_bytes(k).saturating_add(plane_bucketed_bytes(v)))
            .fold(0, usize::saturating_add);
        let has_tq4_boundary_q8 = self.quant.is_some_and(|q| q.is_tq4())
            && self
                .k_pool
                .iter()
                .zip(&self.v_pool)
                .any(|(k, v)| k.as_single().is_some() && v.as_single().is_some());
        planes.saturating_add(paged_scratch_allowance(
            self.num_blocks(),
            self.hkv,
            self.block_size,
            self.head_dim,
            self.dtype,
            has_tq4_boundary_q8,
            self.quant.is_some_and(|q| q.is_tq4()),
        ))
    }

    /// Static pre-allocation page-bucketed byte estimate matching [`Self::bucketed_bytes`].
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_bucketed_bytes(
        layers: usize,
        num_blocks: usize,
        hkv: usize,
        block_size: usize,
        head_dim: usize,
        dtype: Dtype,
        quant: Option<KvQuant>,
        tq4_protect_boundaries: bool,
    ) -> usize {
        if let Some(widths) = quant.and_then(KvQuant::sealed_widths) {
            return super::paged_sealed::seal_tx::estimate(layers, num_blocks, hkv, head_dim, widths);
        }
        let blk_rows = num_blocks.saturating_mul(hkv).saturating_mul(block_size);
        let dense_side = crate::alloc::bucket(blk_rows.saturating_mul(head_dim).saturating_mul(dtype.size()));
        let q8_side = crate::alloc::bucket(
            blk_rows
                .saturating_mul(KvQuant::Q8.row_words(head_dim, dtype))
                .saturating_mul(Dtype::U32.size()),
        );
        let tq4_side = crate::alloc::bucket(
            blk_rows.saturating_mul(head_dim / 8).saturating_mul(Dtype::U32.size()),
        )
        .saturating_add(crate::alloc::bucket(
            blk_rows.saturating_mul(head_dim / 64).saturating_mul(Dtype::F16.size()),
        ));
        let interior_bytes = match quant {
            None => dense_side.saturating_mul(2),
            Some(KvQuant::Affine { .. }) => q8_side.saturating_mul(2),
            Some(KvQuant::Tq4) => tq4_side.saturating_mul(2),
            Some(KvQuant::TqK8V4) => q8_side.saturating_add(tq4_side),
            _ => dense_side.saturating_mul(2),
        };
        let boundary_layers = if quant.is_some_and(|q| q.is_tq4()) && tq4_protect_boundaries { layers.min(2) } else { 0 };
        let interior_layers = layers.saturating_sub(boundary_layers);
        let has_tq4_boundary_q8 = boundary_layers > 0;
        let planes = boundary_layers
            .saturating_mul(q8_side.saturating_mul(2))
            .saturating_add(interior_layers.saturating_mul(interior_bytes));
        planes.saturating_add(paged_scratch_allowance(
            num_blocks,
            hkv,
            block_size,
            head_dim,
            dtype,
            has_tq4_boundary_q8,
            quant.is_some_and(|q| q.is_tq4()),
        ))
    }

    /// Convenience wrapper over [`Self::estimate_bucketed_bytes`] for a loaded [`crate::nn::LlamaModel`].
    pub fn estimate_bucketed_bytes_for_model(
        model: &crate::nn::LlamaModel,
        num_blocks: usize,
        block_size: usize,
        cfg: &KvCacheConfig,
    ) -> usize {
        let (layers, hkv, head_dim) = super::PagedPoolGeometry::estimate_dims(model);
        let dt = cfg.store_dt(model.activation_dtype());
        let bytes = Self::estimate_bucketed_bytes(
            layers,
            num_blocks,
            hkv,
            block_size,
            head_dim,
            dt,
            cfg.quant,
            cfg.tq4_protect_boundaries,
        );
        if cfg.quant.is_some_and(KvQuant::is_sealed) && cfg.dyadic_sparse.is_some() {
            bytes.saturating_add(super::paged_sealed::seal_tx::sparse_pool_estimate(
                layers, num_blocks, hkv, head_dim,
            ))
        } else { bytes }
    }

    pub fn set_on_block_free(&self, hook: Arc<dyn Fn(u32) + Send + Sync>) {
        lock_alloc(&self.alloc).set_on_free(hook);
    }

    pub fn flush_sealed_page_flags(&mut self) -> Result<()> {
        if let Some(sealed) = &mut self.sealed {
            sealed.flush_page_flags()?;
        }
        Ok(())
    }

    pub(crate) fn sparse_top_k(&self) -> usize {
        self.sealed.as_ref().map_or(0, super::paged_sealed::seal_tx::SealedPool::sparse_top_k)
    }

    pub fn extract_sealed_page(&self, layer: usize, page_id: u32) -> Result<super::paged_sealed::seal_tx::RawSealedPage> {
        self.sealed
            .as_ref()
            .ok_or_else(|| Error::Unsupported("sealed paged pool required".into()))?
            .extract_page(layer, page_id)
    }

    pub fn extract_sealed_pages(&self, reqs: &[(usize, u32)]) -> Result<Vec<super::paged_sealed::seal_tx::RawSealedPage>> {
        self.sealed.as_ref().ok_or_else(|| Error::Unsupported("sealed paged pool required".into()))?.extract_pages(reqs)
    }

    pub fn upload_sealed_pages(&mut self, pages: &[(usize, u32, reference::tq4::CodeWidth, &[u8])]) -> Result<Vec<bool>> {
        self.sealed.as_mut().ok_or_else(|| Error::Unsupported("sealed paged pool required".into()))?.upload_pages(pages)
    }

    pub fn upload_sealed_page(&mut self, layer: usize, page_id: u32, v_width: reference::tq4::CodeWidth, payload: &[u8]) -> Result<()> {
        self.sealed
            .as_mut()
            .ok_or_else(|| Error::Unsupported("sealed paged pool required".into()))?
            .upload_page(layer, page_id, v_width, payload)
    }

    /// Gather one slot's pending dense logical K/V (`[1, H_kv, view.len, D]`) and attend via
    /// `AttnImpl::Exact.attend` so multi-row full-causal Exact prefill preserves masked future
    /// non-finite propagation identically to contiguous `KvCache`.
    pub(super) fn attend_dense_exact_causal_slot(
        &self,
        k_plane: &KvPlane,
        v_plane: &KvPlane,
        view: PagedSeqView<'_>,
        q: &Array,
        scale: f32,
        offset: u32,
    ) -> Result<Array> {
        let bs = self.block_size;
        let n_blks = view.len.div_ceil(bs);
        let num_blocks = self.num_blocks();
        let idx = Array::from_indices(&view.blocks[..n_blks], &[n_blks], self.device)?;
        let gather = |p: &KvPlane| -> Result<Array> {
            let KvPlane::Single(a) = p else {
                return Err(Error::Unsupported(
                    "PagedBatchWriteTx: exact full-causal gather requires dense KvPlane".into(),
                ));
            };
            let e = a.shape()[3];
            a.try_reshape(&[num_blocks, self.hkv * bs * e])?
                .try_take_rows(&idx)?
                .try_reshape(&[n_blks, self.hkv, bs, e])?
                .try_transpose(&[1, 0, 2, 3])?
                .try_contiguous()?
                .try_reshape(&[1, self.hkv, n_blks * bs, e])?
                .try_slice(2, 0, view.len)
        };
        let (mut k_full, mut v_full) = (gather(k_plane)?, gather(v_plane)?);
        if !crate::kvcache::operand_ok(q, &k_full, &v_full) {
            k_full = k_full.try_astype(q.dtype())?;
            v_full = v_full.try_astype(q.dtype())?;
        }
        AttnImpl::Exact.attend(q, &k_full, &v_full, scale, crate::AttnMask::Causal { offset, window: 0 })
    }
}
