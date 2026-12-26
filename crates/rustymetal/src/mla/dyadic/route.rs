use reference::ops::{add, sub};

use super::CONTENT;

pub(super) const WORDS: usize = CONTENT / 32;

pub(super) fn sketch(row: &[f32], sign: &[u32]) -> [u32; WORDS] {
    if row[..CONTENT].iter().any(|x| !x.is_finite()) {
        return [0; WORDS];
    }
    let mut x = [0.0; CONTENT];
    for (j, v) in x.iter_mut().enumerate() {
        *v = f32::from_bits(row[j].to_bits() ^ ((sign[j / 32] >> (j % 32) & 1) << 31));
    }
    for stage in 0..9 {
        let step = 1 << stage;
        for group in x.chunks_exact_mut(2 * step) {
            let (left, right) = group.split_at_mut(step);
            for (a, b) in left.iter_mut().zip(right) {
                let sum = add(*a, *b);
                *b = sub(*a, *b);
                *a = sum;
            }
        }
    }
    let mut words = [0; WORDS];
    for (i, v) in x.into_iter().enumerate() {
        if v.is_finite() && v >= 0.0 {
            words[i / 32] |= 1 << (i % 32);
        }
    }
    words
}

pub(super) fn select(query: &[[u32; WORDS]], pages: &[u32], k: usize) -> Vec<usize> {
    let mut keys: Vec<_> = pages
        .as_chunks::<WORDS>()
        .0
        .iter()
        .enumerate()
        .map(|(id, page)| {
            let matches = query
                .iter()
                .map(|q| CONTENT as u32 - q.iter().zip(page).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>())
                .max()
                .unwrap_or(0);
            (matches << 20) | id as u32
        })
        .collect();
    if k < keys.len() {
        keys.select_nth_unstable_by(k, |a, b| b.cmp(a));
        keys.truncate(k);
    }
    let mut ids: Vec<_> = keys.into_iter().map(|key| (key & 0xfffff) as usize).collect();
    ids.sort_unstable();
    ids
}
