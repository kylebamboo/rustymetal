//! Sparse decode over the already compressed, unquantised Classic MLA latent.
use crate::array::NodeIds;
use crate::kvcache::{KvCache, MlaSparseLayer};
use crate::{Array, Dtype, Error, Result};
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
    /// Return a pending sparse decode from the committed prefix plus the current token.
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
        let &[b, _, 1, WIDTH] = q.shape() else { return Ok(None) };
        if self.config().quant.is_some() || self.in_spec_verify || self.capture_spec_steps || self.has_mm_positions() {
            return Ok(None);
        }
        let blocks = self.len().saturating_sub(SINK) / PAGE;
        if blocks <= config.top_k {
            return Ok(Some(q.try_fast_mla_attention(
                active,
                CONTENT,
                scale,
                self.len(),
                true,
            )?));
        }
        if blocks > MAX_BLOCKS {
            return Err(Error::Unsupported(
                "dyadic sparse MLA exceeds 65535 middle blocks".into(),
            ));
        }
        let old = self
            .mla_store(layer)
            .ok_or_else(|| Error::Internal("dyadic sparse MLA missing latent prefix".into()))?;
        let id = NodeIds::of([old]);
        let mut states = self.mla_sparse.lock().unwrap_or_else(|poison| poison.into_inner());
        let state = states.entry(layer).or_insert_with(|| empty_layer(id.clone(), b));
        if id != state.source || blocks < state.blocks || b != state.forest.len() {
            *state = empty_layer(id, b);
        }
        if state.uploaded.is_none() || state.blocks != blocks {
            tree::refresh(state, old, blocks, layer, rotary)?;
        }
        let metadata = state
            .uploaded
            .as_ref()
            .ok_or_else(|| Error::Internal("dyadic sparse MLA missing metadata".into()))?;
        let result = build(q, active, metadata, config.top_k, scale)?;
        state.source = NodeIds::of([updated]);
        Ok(Some(result))
    }
}

fn empty_layer(source: NodeIds, batch: usize) -> MlaSparseLayer {
    MlaSparseLayer {
        source,
        blocks: 0,
        sketches: vec![Vec::new(); batch],
        forest: (0..batch).map(|_| Vec::new()).collect(),
        uploaded: None,
    }
}

fn build(q: &Array, kv: &Array, metadata: &[Array; 3], k: usize, scale: f32) -> Result<Array> {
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
    // The five-input overload stores the block budget instead of a position. Its causal
    // single query is always at the last visible row of the latent view.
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
        vec![
            q.try_contiguous()?,
            kv.clone(),
            metadata[0].clone(),
            metadata[1].clone(),
            metadata[2].clone(),
        ],
    )
}
