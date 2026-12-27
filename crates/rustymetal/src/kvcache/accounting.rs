//! Resident buffer accounting for KV caches.

use super::{Array, KvCache};
use std::collections::HashSet;
use std::sync::Arc;

fn add_array_unique_bytes(a: &Array, seen: &mut HashSet<usize>) -> usize {
    let mut cur = a.clone();
    loop {
        match (cur.storage(), cur.pending()) {
            (Some(s), _) => {
                return if seen.insert(Arc::as_ptr(&s) as usize) {
                    s.buffer().len()
                } else {
                    0
                };
            }
            (None, Some((crate::array::Prim::View | crate::array::Prim::MlaDyadicReady, ins))) => cur = ins[0].clone(),
            _ => return crate::alloc::bucket(cur.size().saturating_mul(cur.dtype().size())),
        }
    }
}

impl KvCache {
    /// Bytes of the buffers the cache holds: every layer's K and V stores (including any shared
    /// trunk, deduplicated by storage buffer) and the linear layers' states, each page-rounded.
    pub fn bytes(&self) -> usize {
        self.add_unique_bytes(&mut HashSet::new())
    }

    /// Add every distinct underlying storage buffer owned or referenced by this cache (including
    /// any `SharedKvTrunk`, private tails, MLA/indexer stores, and recurrent states) into `seen`,
    /// returning the newly counted bytes. Deduplicates shared buffers across caches by `Arc<Storage>`.
    pub fn add_unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let mut total = self.dyadic.as_ref().map_or(0, |state| state.add_unique_bytes(seen));
        let mla_sparse = self.mla_sparse.lock().unwrap_or_else(|p| p.into_inner());
        for array in mla_sparse.values().flat_map(|state| state.uploaded.iter().flatten().chain(state.gpu.iter().flatten())) {
            total = total.saturating_add(add_array_unique_bytes(array, seen));
        }
        if let Some(ref tr) = self.shared_trunk {
            total = total.saturating_add(tr.add_unique_bytes(seen));
        }
        for a in self.arrays() {
            total = total.saturating_add(add_array_unique_bytes(a, seen));
        }
        if let Some(views) = self.logical_views.get() {
            let mut arrs = Vec::new();
            for cell in views {
                if let Some(Some((k, v))) = cell.get() {
                    k.push_arrays(&mut arrs);
                    v.push_arrays(&mut arrs);
                }
            }
            for a in arrs {
                total = total.saturating_add(add_array_unique_bytes(a, seen));
            }
        }
        total
    }
}
