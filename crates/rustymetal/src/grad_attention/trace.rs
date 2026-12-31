//! Actual VJP geometry and producer scopes. This module observes the stock graph.
use crate::array::train_trace::{self, Attention, BF16_OFFSET_ALIGNMENT_ELEMS, Phase, Role, Scope};
use crate::{Array, Device, Dtype};
use std::sync::Arc;

pub(super) fn backward_route(q: &Array, k: &Array, v: &Array, g: &Array) -> Option<Attention> {
    let tag = train_trace::current()?;
    let Role::AttentionForward(mut a) = tag.role else {
        return None;
    };
    a.eligible &= cfg!(target_os = "macos")
        && a.kv_heads > 0
        && a.q_heads.is_multiple_of(a.kv_heads)
        && [q, k, v, g].into_iter().all(layout_supported);
    Some(a)
}

fn layout_supported(x: &Array) -> bool {
    if x.device() != Device::Gpu
        || x.dtype() != Dtype::BF16
        || !x.offset().is_multiple_of(BF16_OFFSET_ALIGNMENT_ELEMS)
    {
        return false;
    }
    // Stock post-RoPE tensors and dO are packed in either BHTD or BTHD order.
    let &[b, h, t, d] = x.shape() else {
        return false;
    };
    let bthd = [h * t * d, d, h * d, 1];
    let packed_bthd = [b, h, t, d]
        .into_iter()
        .zip(x.strides())
        .zip(bthd)
        .all(|((len, &s), expected)| len <= 1 || usize::try_from(s).ok() == Some(expected));
    (x.is_row_major() || packed_bthd)
        && x.offset()
            .checked_add(x.size())
            .is_some_and(|end| u32::try_from(end).is_ok())
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn stage0_attention_layout_checks_bf16_element_offsets() {
    let _serial = crate::alloc::fault::GPU_COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let data = Array::from_slice(&[0.25f32; 24], &[24], Device::Gpu)
        .unwrap()
        .try_astype(Dtype::BF16)
        .unwrap();
    for (offset, aligned) in [(0, true), (1, false), (8, true)] {
        let x = data
            .try_slice(0, offset, offset + 16)
            .unwrap()
            .try_reshape(&[1, 2, 2, 4])
            .unwrap();
        assert_eq!(x.offset(), offset);
        assert_eq!(layout_supported(&x), aligned);
    }
}

pub(super) fn chunk(
    route: Option<Attention>,
    query: (usize, usize),
    keys: (usize, usize),
) -> Option<Attention> {
    route.map(|mut a| {
        a.query = query;
        a.keys = keys;
        a.eligible &= query.0 < query.1 && keys.0 < keys.1;
        a
    })
}

pub(super) fn score_scope(route: Option<Attention>) -> Scope {
    Scope::with(|tag| {
        tag.phase = Phase::Replay;
        tag.role = route.map_or(Role::Other, Role::AttentionScores);
    })
}

pub(super) fn value_scope() -> Scope {
    Scope::with(|tag| {
        if let Role::AttentionScores(a) = tag.role {
            tag.role = Role::AttentionValue(a);
        }
    })
}

#[derive(Default)]
pub(super) struct Contributors {
    active: Vec<Attention>,
    all: Vec<Attention>,
}

impl Contributors {
    pub(super) fn advance(&mut self, lo: usize) {
        self.active.retain(|a| a.keys.1 > lo);
    }

    pub(super) fn push(&mut self, chunk: Option<Attention>) {
        if let Some(chunk) = chunk {
            self.active.push(chunk);
            self.all.push(chunk);
        }
    }

    pub(super) fn overlap(&self, keys: (usize, usize)) -> Scope {
        self.scope(
            self.active
                .iter()
                .copied()
                .filter(|a| a.keys.1 > keys.0 && a.keys.0 < keys.1),
            keys,
        )
    }

    pub(super) fn finish(&self, keys: (usize, usize)) -> Scope {
        self.scope(self.all.iter().copied(), keys)
    }

    fn scope(
        &self,
        mut chunks: impl Iterator<Item = Attention> + Clone,
        keys: (usize, usize),
    ) -> Scope {
        Scope::with(|tag| {
            tag.role = match chunks.next() {
                Some(mut a) => {
                    let first = (a.query, a.keys);
                    a.eligible &= chunks.clone().all(|a| a.eligible);
                    a.keys = keys;
                    let ranges = std::iter::once(first)
                        .chain(chunks.map(|a| (a.query, a.keys)))
                        .collect::<Arc<[_]>>();
                    Role::AttentionFold(a, ranges)
                }
                None => Role::Other,
            };
        })
    }
}
