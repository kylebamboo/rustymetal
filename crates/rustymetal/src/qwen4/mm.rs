//! Image tokens in Qwen4 forwards (docs/VISION.md §5.2): media token ids become the image's
//! projector rows (and the image placeholder id for N-gram PLE hashing), and positions follow
//! interleaved M-RoPE: an image of `nx x ny` tokens starting at position `p0` places token `k`
//! at `(t, h, w) = (p0, p0 + k / nx, p0 + k % nx)` and advances the position by `max(nx, ny)`.
//! A forward whose tokens and cache hold no image takes none of these paths.

use crate::nn::{KvCache, LlamaModel};
use crate::vision::media;
pub(crate) use crate::vision::mm_splice::{check_sections, embed, imrope_axis, model_tokens};
use crate::vision::mm_splice::Entries;
use crate::{Array, Device, Error, Result};

/// `(t, h, w)` positions of `toks` appended to `cache` (or to an empty context), or `None` when
/// neither holds an image: then every position is the row index, as for any text model.
pub(crate) fn positions(model: &LlamaModel, cache: Option<&KvCache>, toks: &[u32]) -> Result<Option<Vec<[u32; 3]>>> {
    let has_media = toks.iter().any(|&t| media::is_media(t));
    if !has_media && !cache.is_some_and(KvCache::has_mm_positions) {
        return Ok(None);
    }
    let next = cache.map_or(0, KvCache::mm_next_pos);
    let mut entries = Entries::new(model);
    place(next, toks, |h| entries.get(h).map(|e| (e.nx, e.ny))).map(Some)
}

/// The position rule: text rows advance by one; image token `k` of an `nx x ny` image starting
/// at `p0` sits at `(p0, p0 + k / nx, p0 + k % nx)` and the image advances by `max(nx, ny)`.
/// `next`: the position of the next text row; `grid`: an image's `(nx, ny)`. Images are whole.
pub(crate) fn place(mut next: u32, toks: &[u32], mut grid: impl FnMut(u32) -> Result<(usize, usize)>) -> Result<Vec<[u32; 3]>> {
    let runs = media::image_runs(toks)?;
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0;
    for (a, e, h) in runs {
        for _ in i..a {
            out.push([next; 3]);
            next += 1;
        }
        let (nx, ny) = grid(h)?;
        if e - a != nx * ny {
            return Err(Error::InvalidArgument(format!("an image of {} tokens has {} in this call (split or truncated)", nx * ny, e - a)));
        }
        let p0 = next;
        for k in 0..(e - a) as u32 {
            out.push([p0, p0 + k / nx as u32, p0 + k % nx as u32]);
        }
        next = p0 + nx.max(ny) as u32;
        i = e;
    }
    for _ in i..toks.len() {
        out.push([next; 3]);
        next += 1;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// QSA pooled keys

/// Multi-axis positions of the rows of the forward in progress, for the pooled keys of blocks
/// that start at or after an image (docs/VISION.md §5.2): a block's pooled key is rotated at the
/// position of its first row. Set for the duration of one sequence's forward by [`MmPoolScope`];
/// unset, a block `b` sits at position `b * kpool` (text only).
pub(crate) struct MmPool {
    /// positions of the cached rows (`[]`: text, position = row), valid below `cached_len`
    pub(crate) cached: std::sync::Arc<Vec<[u32; 3]>>,
    pub(crate) cached_len: usize,
    /// positions of the forward's new rows `cached_len ..`
    pub(crate) new: Vec<[u32; 3]>,
    pub(crate) sections: [usize; 4],
}

impl MmPool {
    fn at(&self, row: usize) -> Option<[u32; 3]> {
        if row < self.cached_len {
            Some(self.cached.get(row).copied().unwrap_or([row as u32; 3]))
        } else {
            self.new.get(row - self.cached_len).copied()
        }
    }
}

thread_local! {
    static MM_POOL: std::cell::RefCell<Option<MmPool>> = const { std::cell::RefCell::new(None) };
}

/// Sets the [`MmPool`] of the current thread until dropped (then restores the previous one).
pub(crate) struct MmPoolScope(Option<MmPool>);

impl MmPoolScope {
    pub(crate) fn new(p: Option<MmPool>) -> MmPoolScope {
        MmPoolScope(MM_POOL.with(|c| c.replace(p)))
    }
}

impl Drop for MmPoolScope {
    fn drop(&mut self) {
        let prev = self.0.take();
        MM_POOL.with(|c| *c.borrow_mut() = prev);
    }
}

/// RoPE tables of the pooled keys of blocks `b0 .. n_pool` (`kpool` rows each) at the position of
/// each block's first row, when an [`MmPool`] is set; `None`: text positions (`b * kpool`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_tables(
    b0: usize,
    n_pool: usize,
    kpool: usize,
    rotary: usize,
    theta: f64,
    scaling: &crate::rope::Scaling,
    seq_len: u64,
    dev: Device,
) -> Result<Option<(Array, Array)>> {
    let flat = MM_POOL.with(|c| -> Result<Option<Vec<u32>>> {
        let g = c.borrow();
        let Some(m) = g.as_ref() else { return Ok(None) };
        let half = rotary / 2;
        let mut flat = Vec::with_capacity(n_pool.saturating_sub(b0) * half);
        for blk in b0..n_pool {
            let p = m.at(blk * kpool).ok_or_else(|| Error::Internal("QSA pool block outside the forward's positions".into()))?;
            for j in 0..half {
                flat.push(match imrope_axis(j, &m.sections) {
                    3 => 0,
                    a => p[a],
                });
            }
        }
        Ok(Some(flat))
    })?;
    let Some(flat) = flat else { return Ok(None) };
    crate::rope::check_dims(scaling, rotary)?;
    let inv = reference::rope::inv_freq(rotary, theta, scaling, seq_len);
    crate::rope::position_tables_amp(&flat, &inv, scaling.attention_factor(), dev).map(Some)
}

/// RoPE cos/sin `[n, rotary / 2]` for multi-axis positions. A text row `(p, p, p)` gets exactly
/// the bits of the 1-D table at position `p`.
pub(crate) fn tables(model: &LlamaModel, pos: &[[u32; 3]], rotary: usize, seq_len: u64, dev: Device) -> Result<(Array, Array)> {
    let c = &model.config;
    let sections = check_sections(model)?;
    crate::rope::check_dims(&c.rope_scaling, rotary)?;
    let inv = reference::rope::inv_freq(rotary, c.rope_theta, &c.rope_scaling, seq_len);
    let half = inv.len();
    let mut flat = Vec::with_capacity(pos.len() * half);
    for p in pos {
        for j in 0..half {
            flat.push(match imrope_axis(j, &sections) {
                3 => 0,
                a => p[a],
            });
        }
    }
    crate::rope::position_tables_amp(&flat, &inv, c.rope_scaling.attention_factor(), dev)
}

/// Rope tables for `t` new rows at `offset`: the 1-D tables unless `pos` is given.
pub(crate) fn rope_for(model: &LlamaModel, pos: Option<&[[u32; 3]]>, offset: u32, t: usize, rotary: usize, end: u64, dev: Device) -> Result<(Array, Array)> {
    match pos {
        Some(p) => tables(model, p, rotary, end, dev),
        None => {
            let c = &model.config;
            crate::rope::scaled_tables(offset, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::imrope_axis;

    #[test]
    fn image_tokens_take_grid_positions_and_advance_by_the_longer_side() {
        use crate::vision::media::token_ids;
        // text 0, 1; a 3 x 2 image (6 tokens) at p0 = 2; text resumes at 2 + 3 = 5
        let toks = [vec![7, 8], token_ids(0, 6), vec![9]].concat();
        let p = super::place(0, &toks, |_| Ok((3, 2))).unwrap_or_default();
        assert_eq!(p, vec![[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5; 3]]);
        // continuing a context at position 40: a tall 1 x 4 image advances by 4
        let r = super::place(40, &[token_ids(1, 4), vec![9]].concat(), |_| Ok((1, 4))).unwrap_or_default();
        assert_eq!(r.first(), Some(&[40; 3]));
        assert_eq!(r.last(), Some(&[44; 3]));
        // two copies of one image back to back
        let two = [token_ids(2, 2), token_ids(2, 2)].concat();
        assert_eq!(super::place(0, &two, |_| Ok((2, 1))).unwrap_or_default(), vec![[0, 0, 0], [0, 0, 1], [2, 2, 2], [2, 2, 3]]);
        let six = token_ids(0, 6);
        assert!(super::place(0, &six[..4], |_| Ok((3, 2))).is_err(), "truncated image");
        assert!(super::place(0, &six[2..], |_| Ok((3, 2))).is_err(), "image without its start");
    }

    #[test]
    fn imrope_sections_cycle_t_h_w() {
        let s = [11, 11, 10, 0];
        let axes: Vec<usize> = (0..32).map(|j| imrope_axis(j, &s)).collect();
        assert_eq!(&axes[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(&axes[27..], &[0, 1, 2, 0, 1]);
        assert!(axes.iter().all(|&a| a < 3));
        assert_eq!(imrope_axis(0, &[0, 1, 1, 0]), 3);
    }
}
