//! Sparse decode over the already compressed, unquantised Classic MLA latent.
use crate::array::NodeIds;
use crate::kvcache::{KvCache, MlaSparseLayer};
use crate::{Array, Device, Dtype, Error, Result};
use reference::rope::Scaling;

mod attention;
mod ops;
#[cfg(test)]
mod precision_tests;
mod route;
#[cfg(test)]
mod tests;
mod tree;

pub(super) use ops::{encode, run_cpu};
pub(crate) use ops::encode_seal;

const CONTENT: usize = 512;
const ROTARY: usize = 64;
const WIDTH: usize = CONTENT + ROTARY;
const SINK: usize = 16;
const PAGE: usize = 64;
const MAX_BLOCKS: usize = (1 << 16) - 1;
const MOMENT: usize = WIDTH * 2 + 2;

pub(crate) struct Rotary<'a> {
    pub theta: f64,
    pub scaling: &'a Scaling,
    pub interleaved: bool,
    pub nope: bool,
}

fn tile(heads: usize) -> usize {
    if heads >= 64 { 16 } else { 8 }
}

fn splits(k: usize) -> usize {
    if k <= 2 {
        1
    } else if k <= 8 {
        2
    } else {
        4
    }
}

impl KvCache {
    fn mla_sparse_eligible(&self) -> bool {
        self.config().quant.is_none() && !self.in_spec_verify && !self.capture_spec_steps && !self.has_mm_positions()
    }

    /// Return a latent view whose GPU graph also seals pages for non-absorbed prefill.
    pub(crate) fn mla_sparse_prefill(
        &self, layer: usize, active: &Array, updated: &Array, rotary: &Rotary<'_>,
    ) -> Result<Option<Array>> {
        let Some(config) = self.config().dyadic_sparse else { return Ok(None) };
        if config.top_k == 0 {
            return Err(Error::InvalidArgument("dyadic sparse top_k must be >= 1".into()));
        }
        if self.mla_sparse_eligible()
            && let Some(([tree, _], true)) = self.mla_seal_gpu(layer, active, updated, rotary)?
        {
            return Ok(Some(active.with_mla_seal(&tree)?));
        }
        Ok(None)
    }

    /// Return an absorbed prefill with page sealing, or a sparse single-query decode.
    pub(crate) fn mla_sparse_step(
        &self,
        layer: usize,
        q: &Array,
        (active, updated): (&Array, &Array),
        scale: f32,
        rotary: &Rotary<'_>,
    ) -> Result<Option<Array>> {
        let Some(config) = self.config().dyadic_sparse else {
            return Ok(None);
        };
        if config.top_k == 0 {
            return Err(Error::InvalidArgument("dyadic sparse top_k must be >= 1".into()));
        }
        let &[b, _, queries, WIDTH] = q.shape() else { return Ok(None) };
        if !self.mla_sparse_eligible() {
            return Ok(None);
        }
        if queries != 1 {
            return self.mla_sparse_prefill(layer, active, updated, rotary)?
                .map(|sealed| q.try_fast_mla_attention(&sealed, CONTENT, scale, self.len(), true))
                .transpose();
        }
        let blocks = self.len().saturating_sub(SINK) / PAGE;
        if active.device() == Device::Gpu {
            let sealed = self.mla_seal_gpu(layer, active, updated, rotary)?;
            if blocks <= config.top_k {
                let dependent = match sealed {
                    Some(([tree, _], true)) => active.with_mla_seal(&tree)?,
                    _ => active.clone(),
                };
                return Ok(Some(q.try_fast_mla_attention(&dependent, CONTENT, scale, self.len(), true)?));
            }
            let (metadata, _) = sealed.ok_or_else(|| Error::Internal("dyadic sparse MLA missing metadata".into()))?;
            return Ok(Some(build(q, active, &metadata, config.top_k, scale)?));
        }
        if blocks <= config.top_k {
            return Ok(Some(q.try_fast_mla_attention(active, CONTENT, scale, self.len(), true)?));
        }
        if blocks > MAX_BLOCKS {
            return Err(Error::Unsupported(
                "dyadic sparse MLA exceeds 65535 middle blocks".into(),
            ));
        }
        let old = self
            .mla_store(layer)
            .ok_or_else(|| Error::Internal("dyadic sparse MLA missing latent prefix".into()))?;
        let dtype_changed = old.dtype() != active.dtype();
        let id = NodeIds::of([old]);
        let mut states = self.mla_sparse.lock().unwrap_or_else(|poison| poison.into_inner());
        let state = states.entry(layer).or_insert_with(|| empty_layer(id.clone(), b));
        if id != state.source || blocks < state.blocks || b != state.forest.len() || dtype_changed {
            *state = empty_layer(id, b);
        }
        if state.uploaded.is_none() || state.blocks != blocks {
            let prefix = if dtype_changed { active } else { old };
            tree::refresh_cpu(state, prefix, blocks, layer, rotary)?;
        }
        let metadata = state
            .uploaded
            .as_ref()
            .ok_or_else(|| Error::Internal("dyadic sparse MLA missing metadata".into()))?;
        let result = build(q, active, metadata, config.top_k, scale)?;
        state.source = NodeIds::of([updated]);
        Ok(Some(result))
    }

    fn mla_seal_gpu(
        &self, layer: usize, active: &Array, updated: &Array, rotary: &Rotary<'_>,
    ) -> Result<Option<([Array; 2], bool)>> {
        let &[batch, 1, rows, WIDTH] = active.shape() else { return Ok(None) };
        if active.device() != Device::Gpu {
            return Ok(None);
        }
        if batch == 0 {
            return Err(ops::bad_shape());
        }
        let blocks = rows.saturating_sub(SINK) / PAGE;
        if blocks == 0 {
            return Ok(None);
        }
        if blocks > MAX_BLOCKS {
            return Err(Error::Unsupported("dyadic sparse MLA exceeds 65535 middle blocks".into()));
        }
        let capacity = (updated.shape()[2].saturating_sub(SINK) / PAGE).clamp(blocks, MAX_BLOCKS);
        let old = self.mla_store(layer);
        let source = NodeIds::of(old);
        let mut states = self.mla_sparse.lock().unwrap_or_else(|poison| poison.into_inner());
        let state = states.entry(layer).or_insert_with(|| empty_layer(source.clone(), batch));
        if state.source != source || state.blocks > blocks || state.forest.len() != batch
            || old.is_some_and(|old| old.dtype() != active.dtype()) {
            *state = empty_layer(source, batch);
        }
        let changed = state.blocks != blocks;
        if changed {
            state.gpu = Some(tree::seal(state.gpu.as_ref(), (state.blocks, blocks, capacity), active, layer, rotary)?);
            state.blocks = blocks;
        }
        state.source = NodeIds::of([updated]);
        Ok(state.gpu.clone().map(|metadata| (metadata, changed)))
    }

}

/// Resident metadata for one latent layer and batch row, including allocator rounding.
pub(crate) fn metadata_bytes(capacity: usize, context: usize) -> usize {
    if context < SINK + PAGE {
        return 0;
    }
    let pages = (capacity.saturating_sub(SINK) / PAGE).min(MAX_BLOCKS);
    crate::alloc::bucket(pages * tree::RECORD * 4) + crate::alloc::bucket(tree::COEFFS * 4)
}

pub(crate) const METADATA_BYTES_PER_TOKEN: usize = tree::RECORD * 4 / PAGE;

fn empty_layer(source: NodeIds, batch: usize) -> MlaSparseLayer {
    MlaSparseLayer {
        source,
        blocks: 0,
        sketches: vec![Vec::new(); batch],
        forest: (0..batch).map(|_| Vec::new()).collect(),
        gpu: None,
        uploaded: None,
    }
}

fn build(q: &Array, kv: &Array, metadata: &[Array], k: usize, scale: f32) -> Result<Array> {
    let &[b, h, 1, WIDTH] = q.shape() else {
        return Err(Error::InvalidArgument(
            "dyadic sparse MLA requires [B,H,1,576] Q".into(),
        ));
    };
    let dtype = q.dtype();
    if !matches!(dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        || q.device() != kv.device()
        || !(dtype == kv.dtype() || dtype == Dtype::F32 && matches!(kv.dtype(), Dtype::F16 | Dtype::BF16))
    {
        return Err(Error::InvalidArgument(
            "dyadic sparse MLA Q/KV device or dtype mismatch".into(),
        ));
    }
    let k = u32::try_from(k).map_err(|_| Error::InvalidArgument("dyadic sparse MLA block budget overflow".into()))?;
    // The sparse overloads store the block budget instead of a position. Its causal
    // single query is always at the last visible row of the latent view.
    let mut inputs = vec![q.try_contiguous()?, kv.clone()];
    inputs.extend_from_slice(metadata);
    Array::op(
        crate::array::Prim::FastMlaAttention {
            dv: CONTENT as u32,
            offset: k,
            scale_bits: dtype.load(dtype.store(scale)).to_bits(),
            causal: true,
        },
        dtype,
        vec![b, h, 1, CONTENT],
        q.device(),
        inputs,
    )
}
