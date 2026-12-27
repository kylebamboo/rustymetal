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
        for _ in 0..layers {
            let page_flags = vec![0u32; pages];
            let page_flags_gpu = Array::from_indices(&page_flags, &[pages], Device::Gpu)?;
            let layer = PackedLayer {
                k: side(widths.0)?,
                v: side(widths.1)?,
                widths: [widths.0, widths.1],
                sparse: None,
                page_flags,
                page_flags_gpu,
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

    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers.iter().flat_map(|layer| layer.k.iter().chain(&layer.v)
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

    pub(crate) fn set_page_v_width_2b(&mut self, layer: usize, page_id: u32, is_2b: bool) -> Result<()> {
        let l = self.layers.get_mut(layer)
            .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of bounds")))?;
        let slot = l.page_flags.get_mut(page_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("page_id {page_id} out of bounds")))?;
        if is_2b {
            *slot |= super::lru_dual::PAGE_FLAG_V_WIDTH_2B;
        } else {
            *slot &= !super::lru_dual::PAGE_FLAG_V_WIDTH_2B;
        }
        l.page_flags_gpu = Array::from_indices(&l.page_flags, &[l.page_flags.len()], Device::Gpu)?;
        Ok(())
    }

    pub(crate) fn page_v_width_2b(&self, layer: usize, page_id: u32) -> bool {
        self.layers
            .get(layer)
            .and_then(|l| l.page_flags.get(page_id as usize))
            .is_some_and(|&f| (f & super::lru_dual::PAGE_FLAG_V_WIDTH_2B) != 0)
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
            let ids = &pages[old_pages..new_pages];
            let ids = Array::from_indices(ids, &[ids.len()], Device::Gpu)?;
            self.layers[layer].seal([&k, &v], layer, &ids)?;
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
        &self, layer: usize, raw: &mut RawLayer, fresh: Option<&[Array; 2]>, pages: &[u32],
        offset: usize, q: &Array, pre_q: Option<&Array>, scale: f32,
    ) -> Result<Array> {
        let packed = &self.layers[layer];
        let pages = &pages[..complete(offset + q.shape()[2])];
        if let Some((state, cfg)) = packed.sparse.as_ref().zip(self.sparse.as_ref())
            && super::ops::use_sparse(q, fresh, pages, cfg)
            && raw.forest.as_ref().is_none_or(|tree| tree.blocks != pages.len())
        {
            raw.forest = Some(state.fold(&packed.v[2], pages, raw.forest.as_deref(), &self.owned)?);
        }
        super::ops::attend(packed, self.desc, raw, fresh, pages, q, pre_q.zip(self.sparse.as_ref()), offset, layer, scale)
    }
}

impl PackedLayer {
    fn seal(&mut self, kv: [&Array; 2], layer: usize, ids: &Array) -> Result<()> {
        let layer = crate::kvcache::u32_of(layer, "layer")?;
        for (i, ((planes, x), width)) in [&mut self.k, &mut self.v].into_iter().zip(kv).zip(self.widths).enumerate() {
            let (qs, meta, means) = super::super::sealed::ops::seal_64(x, layer, i == 1, width)?;
            for (p, a) in planes.iter_mut().zip([qs, meta, means]) {
                *p = Array::try_paged_kv_write(p, &a, ids, p.shape()[2], 0)?;
            }
        }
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
    side(widths.0).saturating_add(side(widths.1)).saturating_mul(layers)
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
