use super::seal_tx::{PagedSealedPageDesc, bucket, zeros};
use crate::array::Prim;
use crate::kvcache::DyadicSparseConfig;
use crate::{Array, Device, Dtype, Error, Result};
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

#[derive(Debug)]
pub(super) struct Forest {
    pub blocks: usize,
    pub array: Array,
    owned: Arc<AtomicUsize>,
}

impl Drop for Forest {
    fn drop(&mut self) {
        self.owned.fetch_sub(bucket(&self.array), Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(super) struct SparseParams {
    pub config: DyadicSparseConfig,
    pub rope: Array,
    pub mask: Array,
    pub amp: f32,
    pub rotary: usize,
}

impl SparseParams {
    pub fn for_model(model: &crate::nn::LlamaModel, desc: PagedSealedPageDesc, config: DyadicSparseConfig) -> Result<Self> {
        if config.top_k == 0 {
            return Err(Error::InvalidArgument("dyadic sparse top_k must be >= 1".into()));
        }
        let c = &model.config;
        if matches!(c.rope_scaling, crate::rope::Scaling::Dynamic { .. }) {
            return Err(Error::Unsupported("paged sparse KV does not support dynamic RoPE scaling".into()));
        }
        let rotary = c.hybrid.as_ref().map_or(desc.dim, |h| h.rotary_dim);
        crate::rope::check_dims(&c.rope_scaling, rotary)?;
        let amp = c.rope_scaling.attention_factor() as f32;
        if amp <= 0.0 || !amp.is_finite() || rotary > desc.dim {
            return Err(Error::InvalidArgument("paged sparse KV received invalid RoPE dimensions or amplitude".into()));
        }
        let freq = reference::rope::inv_freq(rotary, c.rope_theta, &c.rope_scaling, 0);
        let mut rope = vec![0; 2 * desc.v_shared_offset];
        let mut mask = [0u32; 16];
        for (a, theta) in freq.into_iter().enumerate() {
            let theta = theta as f32;
            if !(0.0 < theta && theta < std::f32::consts::TAU) {
                return Err(Error::InvalidArgument("paged sparse KV received an invalid RoPE frequency".into()));
            }
            let b = a + rotary / 2;
            rope[2 * a] = b as u32;
            rope[2 * a + 1] = (-theta).to_bits();
            rope[2 * b] = a as u32;
            rope[2 * b + 1] = theta.to_bits();
            if reference::ops::mul(theta, 63.0) >= std::f32::consts::FRAC_PI_2 {
                for col in [a, b] { mask[col / 32] |= 1 << (col % 32); }
            }
        }
        Ok(Self {
            config, amp, rotary,
            rope: Array::from_indices(&rope, &[rope.len()], Device::Gpu)?,
            mask: Array::from_indices(&mask, &[mask.len()], Device::Gpu)?,
        })
    }
}

#[derive(Clone)]
pub(super) struct SparseLayer {
    pub headers: Array,
    pub sketches: Array,
}

impl SparseLayer {
    pub fn new(pages: usize, h: usize, desc: PagedSealedPageDesc) -> Result<Self> {
        Ok(Self {
            headers: zeros([pages, h, 1, 2 * desc.v_shared_offset], Dtype::F32)?,
            sketches: zeros([pages, h, 1, desc.dim.div_ceil(32)], Dtype::U32)?,
        })
    }

    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        [&self.headers, &self.sketches].into_iter()
    }

    pub fn seal(&mut self, cfg: &SparseParams, desc: PagedSealedPageDesc, keys: &Array, ids: &Array) -> Result<()> {
        let h = keys.shape()[1];
        let blocks = ids.size();
        let d = desc.v_shared_offset;
        let headers = Array::op(Prim::PagedDyadicHeader, Dtype::F32, vec![1, h, blocks, 2 * d],
            Device::Gpu, vec![keys.try_contiguous()?])?;
        let pre_means = headers.try_slice(3, 0, desc.dim)?;
        let signs = project(&pre_means, &cfg.mask)?;
        self.headers = Array::try_paged_kv_write(&self.headers, &headers, ids, 1, 0)?;
        self.sketches = Array::try_paged_kv_write(&self.sketches, &signs, ids, 1, 0)?;
        Ok(())
    }

    pub fn fold(&self, vmean: &Array, pages: &[u32], previous: Option<&Forest>, owned: &Arc<AtomicUsize>) -> Result<Arc<Forest>> {
        let start = previous.map_or(0, |f| f.blocks);
        let suffix = Array::from_indices(&pages[start..], &[pages.len() - start], Device::Gpu)?;
        let start_block = crate::kvcache::u32_of(start, "paged dyadic prefix length")?;
        let prior = previous.map_or(&self.headers, |f| &f.array);
        let array = Array::op(
            Prim::PagedDyadicFold { start_block }, Dtype::F32, vec![self.headers.shape()[1], 16, self.headers.shape()[3] / 2 * 3],
            Device::Gpu, vec![self.headers.clone(), vmean.clone(), suffix, prior.clone()],
        )?;
        owned.fetch_add(bucket(&array), Ordering::Relaxed);
        Ok(Arc::new(Forest { blocks: pages.len(), array, owned: Arc::clone(owned) }))
    }
}

pub(super) fn project(x: &Array, mask: &Array) -> Result<Array> {
    let mut shape = x.shape().to_vec();
    shape[3] = shape[3].div_ceil(32);
    Array::op(Prim::PagedDyadicSign, Dtype::U32, shape, Device::Gpu, vec![x.try_contiguous()?, mask.clone()])
}
