//! Sequential page-cache readahead (`--prefetch`) for GGUF weight shards, carving out host-only
//! Per-Layer Embedding / Engram tables (`per_layer_token_embd.*`) so multi-hundred-GB mapped tables
//! never trigger `MADV_WILLNEED` OOM.

use super::Gguf;
use crate::filemap::FileImage;

/// Whether `name` belongs to the host-only `per_layer_token_embd.*` tensor family (e.g.
/// `per_layer_token_embd.weight`, `per_layer_token_embd.scale`).
#[inline]
pub(super) fn is_ple_tensor_name(name: &str) -> bool {
    name == "per_layer_token_embd" || name.starts_with("per_layer_token_embd.")
}

/// Non-empty `(offset, len)` page-in spans within `[raw, map_len)` after carving out every
/// `[start, end)` range in `excluded` (arbitrary order, possibly overlapping or adjacent).
pub(super) fn prefetch_shard_ranges(
    raw: usize,
    map_len: usize,
    excluded: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if map_len <= raw {
        return Vec::new();
    }
    let mut holes: Vec<(usize, usize)> = excluded
        .iter()
        .filter_map(|&(s, e)| {
            let (lo, hi) = (s.max(raw), e.min(map_len));
            (hi > lo).then_some((lo, hi))
        })
        .collect();
    if holes.is_empty() {
        return vec![(raw, map_len - raw)];
    }
    holes.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(holes.len());
    for (lo, hi) in holes {
        if let Some(last) = merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    let mut out = Vec::with_capacity(merged.len() + 1);
    let mut cur = raw;
    for (lo, hi) in merged {
        if lo > cur {
            out.push((cur, lo - cur));
        }
        cur = cur.max(hi);
    }
    if cur < map_len {
        out.push((cur, map_len - cur));
    }
    out
}

impl Gguf {
    /// Hint the kernel to read each shard’s device-weight data into the page cache now,
    /// sequentially and in the background (`--prefetch`): a model that is not cached otherwise
    /// pages its weights in on demand, in the order its first tokens touch them. All
    /// `per_layer_token_embd.*` ranges are skipped so 20–209 GB PLE/Engram shards never hit
    /// `MADV_WILLNEED` OOM (`PleTable`'s warmup gate alone decides their residency). No effect on
    /// a file read into memory ([`crate::set_map_weight_files`]).
    pub fn prefetch_weights(&self) {
        let excluded = |name: &str| {
            is_ple_tensor_name(name)
                || (self.embed_barrier_active && name == super::open_plan::EMBED_NAME)
                || (self.mtp_skipped && super::is_mtp_tensor(name, self.physical_layers, self.block_count))
        };
        if !self.header.tensors.iter().any(|t| excluded(&t.name)) {
            return self.images.iter().for_each(FileImage::prefetch);
        }
        for (shard_idx, img) in self.images.iter().enumerate() {
            let barriers: Vec<(usize, usize)> = self
                .header
                .tensors
                .iter()
                .enumerate()
                .filter(|&(ti, t)| {
                    self.tensor_shard[ti] == shard_idx
                        && excluded(&t.name)
                        && t.nbytes > 0
                })
                .map(|(_, t)| (t.offset, t.offset.saturating_add(t.nbytes)))
                .collect();
            let Some(&(first_b, first_e)) = barriers.first() else {
                img.prefetch();
                continue;
            };
            let Some((m, abs_first_b, _)) = img.release_target(first_b, first_e) else {
                continue;
            };
            let raw = abs_first_b - first_b;
            let abs_excl: Vec<(usize, usize)> = barriers
                .into_iter()
                .map(|(b, e)| (raw.saturating_add(b), raw.saturating_add(e)))
                .collect();
            for (off, len) in prefetch_shard_ranges(raw, m.as_bytes().len(), &abs_excl) {
                let begin = off - raw;
                let end = begin + len;
                // The carved range can consist entirely of padding between excluded tensors.
                if self.header.tensors.iter().enumerate().any(|(i, t)| {
                    self.tensor_shard[i] == shard_idx && !excluded(&t.name)
                        && t.nbytes != 0 && t.offset < end && t.offset + t.nbytes > begin
                }) {
                    m.advise_willneed(off, len);
                }
            }
        }
    }
}
