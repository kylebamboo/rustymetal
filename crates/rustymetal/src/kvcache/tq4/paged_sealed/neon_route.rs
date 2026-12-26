//! CPU differential oracle for page-indexed sketches.

use crate::{Error, Result};

pub(super) fn route(
    distance: impl Fn(&[u32], &[u32]) -> usize,
    dims: [usize; 3],
    queries: &[u32],
    sketches: &[u32],
    page_ids: &[u32],
    top_k: usize,
) -> Result<Vec<u32>> {
    let [dim, heads, gqa] = dims;
    let words = dim.div_ceil(32);
    let query_stride = gqa.checked_mul(words).unwrap_or(0);
    let page_stride = heads.checked_mul(words).unwrap_or(0);
    if !matches!(dim, 64 | 80 | 128 | 256 | 512)
        || query_stride == 0
        || page_stride == 0
        || !sketches.len().is_multiple_of(page_stride)
        || heads.checked_mul(query_stride) != Some(queries.len())
        || page_ids.len() > 1 << 20
        || page_ids.iter().any(|&page| page as usize >= sketches.len() / page_stride)
    {
        return Err(Error::InvalidArgument("paged dyadic router: invalid sketch or page-table shape".into()));
    }
    let k = top_k.min(page_ids.len());
    let mut selected = Vec::with_capacity(heads * k);
    for (head, group) in queries.chunks_exact(query_stride).enumerate() {
        let mut scores: Vec<_> = page_ids
            .iter()
            .enumerate()
            .map(|(logical, &page)| {
                let at = page as usize * page_stride + head * words;
                let sketch = &sketches[at..at + words];
                let mismatches = group.chunks_exact(words).map(|query| distance(query, sketch)).min().unwrap_or(dim);
                let matches = dim.saturating_sub(mismatches) as u32;
                (matches << 20) | (logical as u32 & 0xfffff)
            })
            .collect();
        if k < scores.len() {
            scores.select_nth_unstable_by(k, |a, b| b.cmp(a));
        }
        let start = selected.len();
        selected.extend(scores[..k].iter().map(|&key| key & 0xfffff));
        selected[start..].sort_unstable();
    }
    Ok(selected)
}
