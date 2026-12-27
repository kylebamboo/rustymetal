use super::{ERR_MODE, MAX_PAGES, PAGE_TOKENS, boundary, complete};
use super::dyadic_state::{Forest, SparseLayer, SparseParams};
use crate::{Array, Device, Dtype, Error, Result};
use reference::tq4::{BLOCK, CodeWidth, SINK_ROWS};
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

#[derive(Clone, Debug, Default)]
pub(crate) struct RawLayer {
    pub(super) sink: Option<Arc<RawPair>>,
    pub(super) tail: Option<Arc<RawPair>>,
    pub(super) forest: Option<Arc<Forest>>,
}

impl RawLayer {
    pub(crate) fn prefix(&self, len: usize) -> Self {
        Self {
            sink: self.sink.clone().filter(|_| len != 0),
            tail: self.tail.clone().filter(|_| len > boundary(complete(len))),
            forest: self.forest.clone().filter(|tree| tree.blocks <= complete(len)),
        }
    }

    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.sink.iter().chain(&self.tail).flat_map(|pair| pair.kv.iter().chain(&pair.pre_k))
            .chain(self.forest.iter().map(|tree| &tree.array))
    }
}

#[derive(Debug)]
pub(super) struct RawPair {
    pub kv: [Array; 2],
    pre_k: Option<Array>,
    bytes: usize,
    owned: Arc<AtomicUsize>,
}

impl RawPair {
    fn new(kv: [Array; 2], pre_k: Option<Array>, limit: usize, owned: &Arc<AtomicUsize>) -> Result<Arc<Self>> {
        let make = |a: Array| Array::try_write_slice(&zeros([1, a.shape()[1], limit, a.shape()[3]], a.dtype())?, &a, 2, 0);
        let kv = kv.map(make);
        let [k, v] = kv;
        let kv = [k?, v?];
        let pre_k = pre_k.map(make).transpose()?;
        Ok(Self::track(kv, pre_k, owned))
    }

    fn track(kv: [Array; 2], pre_k: Option<Array>, owned: &Arc<AtomicUsize>) -> Arc<Self> {
        let bytes = kv.iter().chain(&pre_k).map(bucket).sum();
        owned.fetch_add(bytes, Ordering::Relaxed);
        Arc::new(Self { kv, pre_k, bytes, owned: Arc::clone(owned) })
    }

    fn append(
        old: Option<&Arc<Self>>, at: usize, kv: [Array; 2], pre_k: Option<Array>,
        limit: usize, owned: &Arc<AtomicUsize>,
    ) -> Result<Arc<Self>> {
        let Some(old) = old else {
            return Self::new(kv, pre_k, limit, owned);
        };
        // The committed slot must own the page exclusively. A radix entry or
        // fork shares it. Write only beyond the committed prefix.
        // An ordinary WriteSlice cannot donate while rollback still owns the base.
        let block = if Arc::strong_count(old) == 1
            && old.kv.iter().chain(&old.pre_k).all(|a| a.donatable(1, 1))
        {
            Some(Array::from_indices(&[0], &[1], Device::Gpu)?)
        } else {
            None
        };
        let write = |base: &Array, src: &Array| match &block {
            Some(ids) => Array::try_paged_kv_write(base, src, ids, limit, at),
            None => Array::try_write_slice(base, src, 2, at),
        };
        let [k, v] = kv;
        let kv = [write(&old.kv[0], &k)?, write(&old.kv[1], &v)?];
        let pre_k = pre_k.as_ref().map(|src| {
            let base = old.pre_k.as_ref().ok_or_else(|| Error::Internal("paged sealed KV pre-RoPE tail is missing".into()))?;
            write(base, src)
        }).transpose()?;
        Ok(Self::track(kv, pre_k, owned))
    }
}

impl Drop for RawPair {
    fn drop(&mut self) {
        self.owned.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(crate) struct PackedLayer {
    pub(super) k: [Array; 3],
    pub(super) v: [Array; 3],
    pub(super) widths: [CodeWidth; 2],
    pub(super) sparse: Option<SparseLayer>,
    pub(crate) page_flags: Vec<u32>,
    pub(super) page_flags_gpu: Array,
    pub(super) v_width_2b_pages: usize,
    pub(super) page_flags_dirty: bool,
}

/// Extracted single `(layer, page_id)` sealed payload ready for host/NVMe spilling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSealedPage {
    pub k_plane: Vec<u8>,
    pub v_qs: Vec<u32>,
    pub v_meta: Vec<u16>,
    pub v_mean: Vec<u16>,
    pub v_width: CodeWidth,
    pub head_dim: usize,
    pub heads: usize,
    pub is_keqv_shared: bool,
}

struct SealedPageWrite {
    layer: usize,
    page_id: u32,
    v_width: CodeWidth,
    ids: Array,
    k: [Array; 3],
    v: [Array; 3],
}

#[derive(Clone, Copy)]
pub(crate) struct PagedSealedPageDesc {
    pub dim: usize,
    pub k_channels: usize,
    pub v_shared_offset: usize,
    pub is_keqv_shared: bool,
    pub v_width_2b: bool,
}

#[derive(Clone)]
pub(crate) struct SealedPool {
    pub(crate) layers: Vec<PackedLayer>,
    pub(super) desc: PagedSealedPageDesc,
    owned: Arc<AtomicUsize>,
    pub(super) sparse: Option<SparseParams>,
}

pub(crate) fn padded_dim(dim: usize) -> usize {
    if dim == 80 { 128 } else { dim }
}

impl SealedPool {
    pub(crate) fn new(layers: usize, pages: usize, heads: usize, dim: usize, widths: (CodeWidth, CodeWidth)) -> Result<Self> {
        if !matches!(dim, 64 | 80 | 128 | 256 | 512) {
            return Err(Error::Unsupported(format!("paged sealed KV does not support head dimension {dim}")));
        }
        let d = padded_dim(dim);
        let side = |width: CodeWidth| -> Result<[Array; 3]> {
            Ok([
                zeros([pages, heads, PAGE_TOKENS, d * width as usize / 32], Dtype::U32)?,
                zeros([pages, heads, PAGE_TOKENS, d / BLOCK], Dtype::F16)?,
                zeros([pages, heads, 1, d], Dtype::F16)?,
            ])
        };
        let mut packed = Vec::with_capacity(layers);
        let init_2b = widths.1 == CodeWidth::Two;
        let init_flag = u32::from(init_2b);
        for _ in 0..layers {
            let page_flags = vec![init_flag; pages];
            let page_flags_gpu = Array::from_indices(&page_flags, &[pages], Device::Gpu)?;
            let layer = PackedLayer {
                k: side(widths.0)?,
                v: side(widths.1)?,
                widths: [widths.0, widths.1],
                sparse: None,
                page_flags,
                page_flags_gpu,
                v_width_2b_pages: if init_2b { pages } else { 0 },
                page_flags_dirty: false,
            };
            crate::eval(&layer.k.iter().chain(&layer.v).collect::<Vec<_>>())?;
            packed.push(layer);
        }
        Ok(Self {
            layers: packed,
            desc: PagedSealedPageDesc {
                dim,
                k_channels: d * 2,
                v_shared_offset: d,
                is_keqv_shared: false,
                v_width_2b: widths.1 == CodeWidth::Two,
            },
            owned: Arc::new(AtomicUsize::new(0)),
            sparse: None,
        })
    }

    pub(crate) fn set_keqv_shared(&mut self, shared: bool) {
        self.desc.is_keqv_shared = shared;
    }

    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers.iter().flat_map(|layer| layer.k.iter().chain(&layer.v)
            .chain(std::iter::once(&layer.page_flags_gpu))
            .chain(layer.sparse.iter().flat_map(SparseLayer::arrays)))
    }

    pub(crate) fn enable_sparse(&mut self, model: &crate::nn::LlamaModel, cfg: crate::kvcache::DyadicSparseConfig) -> Result<()> {
        self.set_sparse(SparseParams::for_model(model, self.desc, cfg)?)
    }

    pub(super) fn set_sparse(&mut self, params: SparseParams) -> Result<()> {
        for layer in &mut self.layers {
            let shape = layer.k[0].shape();
            let sparse = SparseLayer::new(shape[0], shape[1], self.desc)?;
            crate::eval(&sparse.arrays().collect::<Vec<_>>())?;
            layer.sparse = Some(sparse);
        }
        self.sparse = Some(params);
        Ok(())
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        self.owned.load(Ordering::Relaxed)
    }

    pub(crate) fn has_sparse(&self) -> bool {
        self.sparse.is_some()
    }

    pub(crate) fn sparse_top_k(&self) -> usize {
        self.sparse.as_ref().map_or(0, |sp| sp.config.top_k)
    }

    pub(crate) fn set_page_v_width_2b(&mut self, layer: usize, page_id: u32, is_2b: bool) -> Result<()> {
        let l = self.layers.get_mut(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds")))?;
        l.set_page_v_width_2b(page_id, is_2b)
    }

    pub(crate) fn flush_page_flags(&mut self) -> Result<()> {
        for l in &mut self.layers {
            l.flush_page_flags()?;
        }
        Ok(())
    }

    pub(crate) fn page_v_width_2b(&self, layer: usize, page_id: u32) -> bool {
        self.layers.get(layer).is_some_and(|l| l.page_v_width_2b(page_id))
    }

    pub(crate) fn extract_page(&self, layer: usize, page_id: u32) -> Result<RawSealedPage> {
        self.extract_pages(&[(layer, page_id)])?.pop()
            .ok_or_else(|| Error::Internal("missing extracted sealed page".into()))
    }

    pub(crate) fn extract_pages(&self, reqs: &[(usize, u32)]) -> Result<Vec<RawSealedPage>> {
        let mut slices = Vec::with_capacity(reqs.len() * 6);
        for &(layer, page_id) in reqs {
            let l = self.layers.get(layer)
                .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds")))?;
            let pid = page_id as usize;
            if pid >= l.page_flags.len() {
                return Err(Error::InvalidArgument(format!("page_id {page_id} out of bounds")));
            }
            for plane in l.k.iter().chain(&l.v) {
                slices.push(plane.try_slice(0, pid, pid + 1)?);
            }
        }
        crate::eval(&slices.iter().collect::<Vec<_>>())?;
        reqs.iter().zip(slices.as_chunks::<6>().0)
            .map(|(&(layer, page_id), planes)| self.read_page_bits(layer, page_id, planes))
            .collect()
    }

    fn read_page_bits(&self, layer: usize, page_id: u32, planes: &[Array]) -> Result<RawSealedPage> {
        let l = &self.layers[layer];
        let d = self.desc.v_shared_offset;
        let heads = l.k[0].shape()[1];
        let read = |i: usize| {
            let a = &planes[i];
            let storage = a.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
            storage.read_bits_range(a.dtype(), a.offset(), a.offset() + a.size())
        };
        let (kq, km, kmean) = (read(0)?, read(1)?, read(2)?);
        let mut k_plane = Vec::with_capacity(kq.len() * 4 + km.len() * 2 + kmean.len() * 2);
        for w in kq { k_plane.extend_from_slice(&w.to_le_bytes()); }
        for m in km { k_plane.extend_from_slice(&(m as u16).to_le_bytes()); }
        for m in kmean { k_plane.extend_from_slice(&(m as u16).to_le_bytes()); }
        let (vq_raw, vm, vmean) = (read(3)?, read(4)?, read(5)?);
        let (v_qs, v_width) = if l.widths[1] == CodeWidth::Four && l.page_v_width_2b(page_id) {
            let blocks = vm.len();
            let mut dense = Vec::with_capacity(blocks * 4);
            for blk in 0..blocks {
                dense.extend_from_slice(&vq_raw[blk * 8..blk * 8 + 4]);
            }
            (dense, CodeWidth::Two)
        } else {
            (vq_raw, l.widths[1])
        };
        Ok(RawSealedPage {
            k_plane,
            v_qs,
            v_meta: vm.into_iter().map(|x| x as u16).collect(),
            v_mean: vmean.into_iter().map(|x| x as u16).collect(),
            v_width,
            head_dim: d,
            heads,
            is_keqv_shared: self.desc.is_keqv_shared,
        })
    }

    pub(crate) fn upload_page(&mut self, layer: usize, page_id: u32, v_width: CodeWidth, payload: &[u8]) -> Result<()> {
        let write = self.prepare_upload(layer, page_id, v_width, payload)?;
        self.apply_uploads(vec![write])
    }

    pub(crate) fn upload_pages(&mut self, pages: &[(usize, u32, CodeWidth, &[u8])]) -> Result<Vec<bool>> {
        let mut accepted = Vec::with_capacity(pages.len());
        let mut writes = Vec::with_capacity(pages.len());
        for &(layer, page_id, v_width, payload) in pages {
            match self.prepare_upload(layer, page_id, v_width, payload) {
                Ok(write) => {
                    writes.push(write);
                    accepted.push(true);
                }
                Err(Error::InvalidArgument(_)) => accepted.push(false),
                Err(e) => return Err(e),
            }
        }
        self.apply_uploads(writes)?;
        Ok(accepted)
    }

    fn prepare_upload(&self, layer: usize, page_id: u32, v_width: CodeWidth, payload: &[u8]) -> Result<SealedPageWrite> {
        let l = self.layers.get(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds")))?;
        if (page_id as usize) >= l.page_flags.len() {
            return Err(Error::InvalidArgument(format!("page_id {page_id} out of bounds")));
        }
        let d = self.desc.v_shared_offset;
        let h = l.k[0].shape()[1];
        let (kb, vb_pool, vb_staged) = (l.widths[0] as usize, l.widths[1] as usize, v_width as usize);
        if vb_staged != vb_pool && !(vb_staged == 2 && vb_pool == 4) {
            return Err(Error::InvalidArgument("incompatible staged v_width for paged sealed pool".into()));
        }
        let kq_n = h * PAGE_TOKENS * (d * kb / 32);
        let meta_n = h * PAGE_TOKENS * (d / BLOCK);
        let mean_n = h * d;
        let vq_staged_n = h * PAGE_TOKENS * (d * vb_staged / 32);
        let need = kq_n * 4 + meta_n * 2 + mean_n * 2 + vq_staged_n * 4 + meta_n * 2 + mean_n * 2;
        if payload.len() != need {
            return Err(Error::InvalidArgument(format!("staged page byte length {} != expected {need}", payload.len())));
        }
        let mut cur = 0usize;
        let take_u32 = |cur: &mut usize, n: usize| -> Vec<u32> {
            let out: Vec<u32> = payload[*cur..*cur + n * 4].as_chunks::<4>().0.iter()
                .map(|&c| u32::from_le_bytes(c)).collect();
            *cur += n * 4;
            out
        };
        let take_u16 = |cur: &mut usize, n: usize| -> Vec<u16> {
            let out: Vec<u16> = payload[*cur..*cur + n * 2].as_chunks::<2>().0.iter()
                .map(|&c| u16::from_le_bytes(c)).collect();
            *cur += n * 2;
            out
        };
        let kq = take_u32(&mut cur, kq_n);
        let km = take_u16(&mut cur, meta_n);
        let kmean = take_u16(&mut cur, mean_n);
        let vq_staged = take_u32(&mut cur, vq_staged_n);
        let vm = take_u16(&mut cur, meta_n);
        let vmean = take_u16(&mut cur, mean_n);
        let vq_gpu = if vb_staged == 2 && vb_pool == 4 {
            let mut scattered = vec![0u32; meta_n * 8];
            for blk in 0..meta_n {
                scattered[blk * 8..blk * 8 + 4].copy_from_slice(&vq_staged[blk * 4..blk * 4 + 4]);
            }
            scattered
        } else {
            vq_staged
        };
        let ids = Array::from_indices(&[page_id], &[1], Device::Gpu)?;
        let k_arrs = [
            Array::from_indices(&kq, &[1, h, PAGE_TOKENS, d * kb / 32], Device::Gpu)?,
            Array::from_bits16(&km, &[1, h, PAGE_TOKENS, d / BLOCK], Dtype::F16, Device::Gpu)?,
            Array::from_bits16(&kmean, &[1, h, 1, d], Dtype::F16, Device::Gpu)?,
        ];
        let v_arrs = [
            Array::from_indices(&vq_gpu, &[1, h, PAGE_TOKENS, d * vb_pool / 32], Device::Gpu)?,
            Array::from_bits16(&vm, &[1, h, PAGE_TOKENS, d / BLOCK], Dtype::F16, Device::Gpu)?,
            Array::from_bits16(&vmean, &[1, h, 1, d], Dtype::F16, Device::Gpu)?,
        ];
        Ok(SealedPageWrite { layer, page_id, v_width, ids, k: k_arrs, v: v_arrs })
    }

    fn apply_uploads(&mut self, writes: Vec<SealedPageWrite>) -> Result<()> {
        if writes.is_empty() { return Ok(()); }
        let mut graphs = vec![None; self.layers.len()];
        for write in &writes {
            let graph = graphs[write.layer].get_or_insert_with(|| {
                let l = &self.layers[write.layer];
                (l.k.clone(), l.v.clone())
            });
            for (dst, src) in graph.0.iter_mut().chain(&mut graph.1).zip(write.k.iter().chain(&write.v)) {
                *dst = Array::try_paged_kv_write(dst, src, &write.ids, dst.shape()[2], 0)?;
            }
        }
        let mut touched = Vec::new();
        for (l, graph) in graphs.into_iter().enumerate() {
            if let Some((k, v)) = graph {
                (self.layers[l].k, self.layers[l].v) = (k, v);
                touched.push(l);
            }
        }
        // Keep flags paired with the upload graph even if eval fails and its
        // idempotent writes have to be retried by the next reader.
        for write in writes {
            self.layers[write.layer].set_page_v_width_2b(write.page_id, write.v_width == CodeWidth::Two)?;
        }
        self.flush_page_flags()?;
        let roots = touched.into_iter().flat_map(|l| self.layers[l].k.iter().chain(&self.layers[l].v)).collect::<Vec<_>>();
        crate::eval(&roots)
    }

    pub(crate) fn desc(&self) -> PagedSealedPageDesc {
        self.desc
    }

    pub(crate) fn bytes(&self) -> usize {
        let config = self.sparse.as_ref().map_or(0, |s| bucket(&s.rope) + bucket(&s.mask));
        self.arrays().map(bucket).fold(self.owned_bytes().saturating_add(config), usize::saturating_add)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write(
        &mut self, layer: usize, before: &RawLayer, pages: &[u32], offset: usize,
        qkv: crate::kvcache::SlotQkv<'_>, pre_rope: Option<&(Array, Array)>, dt: Dtype,
    ) -> Result<(RawLayer, Option<[Array; 2]>)> {
        if qkv.q.device() != Device::Gpu {
            return Err(Error::Unsupported(ERR_MODE.into()));
        }
        let end = offset + qkv.q.shape()[2];
        let old_pages = complete(offset);
        let new_pages = complete(end);
        if new_pages > MAX_PAGES {
            return Err(Error::Unsupported("paged sealed KV exceeds 16 dyadic levels".into()));
        }
        let dim = self.desc.v_shared_offset;
        let n_sink = SINK_ROWS.saturating_sub(offset).min(end - offset);
        let [k, v] = [qkv.k, qkv.v].map(|x| pad(x, dim).and_then(|a| a.try_astype(dt)));
        let kv = [k?, v?];
        let sink = if n_sink == 0 {
            before.sink.clone()
        } else {
            let sides = slice_rows(&kv, 0, n_sink)?;
            Some(RawPair::append(before.sink.as_ref(), offset, sides, None, SINK_ROWS, &self.owned)?)
        };
        let old_tail = offset.saturating_sub(boundary(old_pages));
        let pre_k = if let Some(cfg) = &self.sparse {
            let (_, k) = pre_rope.ok_or_else(|| Error::InvalidArgument("paged sparse KV requires pre-RoPE queries and keys".into()))?;
            let k = k.try_slice(2, n_sink, end - offset)?.try_astype(Dtype::F32)?;
            Some(pad(&super::ops::rotary_scale(&k, cfg)?, dim)?)
        } else { None };
        let packed_rows = PAGE_TOKENS * (new_pages - old_pages);
        if packed_rows == 0 {
            let tail = if end - offset == n_sink {
                None
            } else {
                let next = slice_rows(&kv, n_sink, end - offset)?;
                Some(RawPair::append(before.tail.as_ref(), old_tail, next, pre_k, PAGE_TOKENS, &self.owned)?)
            };
            return Ok((RawLayer { sink, tail, forest: before.forest.clone() }, None));
        }
        let live = join(&kv, (n_sink, end - offset), before.tail.as_deref(), old_tail)?;
        let pre_k = match pre_k {
            Some(k) if old_tail != 0 => {
                let prev = before.tail.as_ref().and_then(|p| p.pre_k.as_ref())
                    .ok_or_else(|| Error::Internal("paged sealed KV pre-RoPE tail is missing".into()))?;
                Some(Array::try_concatenate(&[&prev.try_slice(2, 0, old_tail)?, &k], 2)?)
            }
            k => k,
        };
        let fresh = {
            let k = live[0].try_slice(2, 0, packed_rows)?;
            let v = live[1].try_slice(2, 0, packed_rows)?;
            let host_ids = &pages[old_pages..new_pages];
            let ids = Array::from_indices(host_ids, &[host_ids.len()], Device::Gpu)?;
            self.layers[layer].seal([&k, &v], layer, host_ids, &ids)?;
            if let (Some(state), Some(raw_k), Some(cfg)) = (&mut self.layers[layer].sparse, &pre_k, &self.sparse) {
                state.seal(cfg, self.desc, &raw_k.try_slice(2, 0, packed_rows)?, &ids)?;
            }
            Some([k.try_contiguous()?, v.try_contiguous()?])
        };
        let tail = if packed_rows == live[0].shape()[2] {
            None
        } else {
            let end = live[0].shape()[2];
            let tail_k = pre_k.as_ref().map(|a| a.try_slice(2, packed_rows, end)).transpose()?;
            Some(RawPair::new([live[0].try_slice(2, packed_rows, end)?, live[1].try_slice(2, packed_rows, end)?],
                tail_k, PAGE_TOKENS, &self.owned)?)
        };
        let forest = before.forest.clone();
        Ok((RawLayer { sink, tail, forest }, fresh))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend(
        &mut self, layer: usize, raw: &mut RawLayer, fresh: Option<&[Array; 2]>, pages: &[u32],
        offset: usize, q: &Array, pre_q: Option<&Array>, scale: f32,
        bypass_sparse: bool, spill_route: Option<super::ops::SpillRouteArg<'_>>,
    ) -> Result<Array> {
        self.layers[layer].flush_page_flags()?;
        let packed = &self.layers[layer];
        let pages = &pages[..complete(offset + q.shape()[2])];
        if !bypass_sparse
            && let Some((state, cfg)) = packed.sparse.as_ref().zip(self.sparse.as_ref())
            && super::ops::use_sparse(q, fresh, pages, cfg)
            && raw.forest.as_ref().is_none_or(|tree| tree.blocks != pages.len())
        {
            raw.forest = Some(state.fold(&packed.v[2], pages, raw.forest.as_deref(), &self.owned)?);
        }
        let sparse = if bypass_sparse { None } else { pre_q.zip(self.sparse.as_ref()) };
        super::ops::attend(packed, self.desc, raw, fresh, pages, q, sparse, offset, layer, scale, spill_route)
    }
}

impl PackedLayer {
    pub(super) fn any_v_width_2b(&self) -> bool {
        self.v_width_2b_pages > 0 && self.widths[1] != CodeWidth::Two
    }

    pub(super) fn page_v_width_2b(&self, page_id: u32) -> bool {
        self.page_flags
            .get(page_id as usize)
            .is_some_and(|&f| (f & super::lru_dual::PAGE_FLAG_V_WIDTH_2B) != 0)
    }

    pub(super) fn set_page_v_width_2b(&mut self, page_id: u32, is_2b: bool) -> Result<()> {
        let slot = self.page_flags.get_mut(page_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("page_id {page_id} out of bounds")))?;
        let was_2b = (*slot & super::lru_dual::PAGE_FLAG_V_WIDTH_2B) != 0;
        if was_2b == is_2b {
            return Ok(());
        }
        if is_2b {
            *slot |= super::lru_dual::PAGE_FLAG_V_WIDTH_2B;
            self.v_width_2b_pages += 1;
        } else {
            *slot &= !super::lru_dual::PAGE_FLAG_V_WIDTH_2B;
            self.v_width_2b_pages = self.v_width_2b_pages.saturating_sub(1);
        }
        self.page_flags_dirty = true;
        Ok(())
    }

    pub(super) fn flush_page_flags(&mut self) -> Result<()> {
        if self.page_flags_dirty {
            self.page_flags_gpu = Array::from_indices(&self.page_flags, &[self.page_flags.len()], Device::Gpu)?;
            self.page_flags_dirty = false;
        }
        Ok(())
    }

    fn seal(&mut self, kv: [&Array; 2], layer: usize, host_ids: &[u32], ids: &Array) -> Result<()> {
        let layer = crate::kvcache::u32_of(layer, "layer")?;
        for (i, ((planes, x), width)) in [&mut self.k, &mut self.v].into_iter().zip(kv).zip(self.widths).enumerate() {
            let (qs, meta, means) = super::super::sealed::ops::seal_64(x, layer, i == 1, width)?;
            for (p, a) in planes.iter_mut().zip([qs, meta, means]) {
                *p = Array::try_paged_kv_write(p, &a, ids, p.shape()[2], 0)?;
            }
        }
        let native_2b = self.widths[1] == CodeWidth::Two;
        for &pid in host_ids {
            self.set_page_v_width_2b(pid, native_2b)?;
        }
        self.flush_page_flags()?;
        Ok(())
    }
}

fn slice_rows(kv: &[Array; 2], start: usize, end: usize) -> Result<[Array; 2]> {
    Ok([kv[0].try_slice(2, start, end)?, kv[1].try_slice(2, start, end)?])
}

fn join(kv: &[Array; 2], (start, end): (usize, usize), old: Option<&RawPair>, keep: usize) -> Result<[Array; 2]> {
    let side = |i: usize| -> Result<Array> {
        let new = kv[i].try_slice(2, start, end)?;
        if keep == 0 {
            return Ok(new);
        }
        let old = old.ok_or_else(|| Error::Internal("paged sealed KV raw page is missing".into()))?;
        Array::try_concatenate(&[&old.kv[i].try_slice(2, 0, keep)?, &new], 2)
    };
    Ok([side(0)?, side(1)?])
}

pub(super) fn bucket(a: &Array) -> usize {
    crate::alloc::bucket(a.size().saturating_mul(a.dtype().size()))
}

pub(super) fn zeros(shape: [usize; 4], dtype: Dtype) -> Result<Array> {
    let scalar = if dtype == Dtype::U32 {
        Array::from_indices(&[0], &[1], Device::Gpu)?
    } else {
        Array::scalar(0.0, Device::Gpu)?.try_astype(dtype)?
    };
    scalar.try_broadcast_to(&shape)?.try_contiguous()
}

pub(super) fn pad(x: &Array, d: usize) -> Result<Array> {
    let &[b, h, t, dim] = x.shape() else {
        return Err(Error::InvalidArgument("paged sealed KV requires rank-4 tensors".into()));
    };
    if dim == d {
        return Ok(x.clone());
    }
    let pad = zeros([b, h, t, d - dim], x.dtype())?;
    Array::try_concatenate(&[x, &pad], 3)
}

pub(crate) fn estimate(layers: usize, pages: usize, heads: usize, dim: usize, widths: (CodeWidth, CodeWidth)) -> usize {
    let d = padded_dim(dim);
    let cells = pages.saturating_mul(heads).saturating_mul(d);
    let side = |width: CodeWidth| {
        let bucket = crate::alloc::bucket;
        bucket(cells.saturating_mul(PAGE_TOKENS / 8 * width as usize))
            .saturating_add(bucket(cells.saturating_mul(2)))
            .saturating_add(bucket(cells.saturating_mul(2)))
    };
    side(widths.0)
        .saturating_add(side(widths.1))
        .saturating_add(crate::alloc::bucket(pages.saturating_mul(4)))
        .saturating_mul(layers)
}

pub(crate) fn sparse_pool_estimate(layers: usize, pages: usize, heads: usize, dim: usize) -> usize {
    let bucket = crate::alloc::bucket;
    let page_heads = pages.saturating_mul(heads);
    let layer = bucket(page_heads.saturating_mul(padded_dim(dim) * 8))
        .saturating_add(bucket(page_heads.saturating_mul(dim.div_ceil(32) * 4)));
    layer.saturating_mul(layers).saturating_add(bucket(padded_dim(dim) * 8) + bucket(64))
}

pub(crate) fn raw_estimate(layers: usize, heads: usize, dim: usize, sparse: bool, slots: usize) -> usize {
    let d = padded_dim(dim);
    let layer_width = d.saturating_mul(heads);
    let bucket = crate::alloc::bucket;
    let sink = bucket(layer_width.saturating_mul(SINK_ROWS * 2));
    let tail = bucket(layer_width.saturating_mul(PAGE_TOKENS * 2));
    let sparse_bytes = if sparse {
        bucket(layer_width.saturating_mul(PAGE_TOKENS * 4))
            .saturating_add(bucket(layer_width.saturating_mul(16 * 3 * 4)))
    } else { 0 };
    sink.saturating_add(tail).saturating_mul(2).saturating_add(sparse_bytes)
        .saturating_mul(layers).saturating_mul(slots)
}
