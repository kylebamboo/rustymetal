//! Ownership of derived metadata for the compressed MLA latent cache.

use super::{Array, KvCache};

/// Derived sparse metadata for a single MLA latent slot. Source identity is weak so cache appends can donate storage.
pub(crate) struct MlaSparseLayer {
    pub source: crate::array::NodeIds,
    pub blocks: usize,
    pub sketches: Vec<Vec<u32>>,
    pub forest: Vec<Vec<Box<[f32]>>>,
    pub gpu: Option<[Array; 2]>,
    pub uploaded: Option<[Array; 3]>,
}

impl KvCache {
    pub(crate) fn clear_mla_sparse(&mut self) {
        self.mla_sparse
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .clear();
    }
}
