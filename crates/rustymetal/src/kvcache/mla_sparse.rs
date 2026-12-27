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
    pub(crate) fn mla_sparse_arrays(&self) -> Vec<Array> {
        let states = self.mla_sparse
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if states.is_empty() {
            return Vec::new();
        }
        (0..self.mla_kv.len())
            .filter_map(|layer| states.get(&layer))
            .flat_map(|state| state.gpu.iter().flatten().cloned())
            .collect()
    }

    /// Materialize cache stores and their independent MLA seal graphs together.
    pub(crate) fn eval_arrays(&self, extra: &[&Array]) -> crate::Result<()> {
        let sparse = self.mla_sparse_arrays();
        let mut roots = self.arrays();
        roots.extend(sparse.iter());
        roots.extend(extra.iter().copied());
        crate::eval(&roots)
    }

    pub(crate) fn clear_mla_sparse(&mut self) {
        self.mla_sparse
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner())
            .clear();
    }
}
