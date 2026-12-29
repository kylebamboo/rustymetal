//! Offline router ablations (`blk_mean` vs `16`-tok sub-means, `8:1`/`4:1`/`1:1` GQA, `LSE-Max`,
//! pure top-`k` `nodes=0`).
//!
//! Hidden from the stable public API and zero-cost when unset.

use super::attention::Rows;
use super::route_ops::HEADER;
use super::routing::{LruRouteState, sketch};
use super::DyadicLayerState;
use crate::kvcache::tq4::sealed::{Attention, SealedPlane};
use crate::kvcache::tq4::u32_of;
use crate::kvcache::{KvCache, KvPlane};
use crate::{Array, Device, Error, Result};
use reference::tq4::{self, BLOCK, QS_WORDS_PER_BLOCK, SEAL_ROWS, SINK_ROWS};

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyadicRouterSource {
    SimHash,
    SimHashNoLru,
    BlkMean64,
    SubMean16,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyadicGqaPool {
    KvHead,
    Group4,
    PerQuery,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyadicScoreNorm {
    LseMax { add_log_len: bool },
    RawMean,
    RawMax,
    CenteredMax,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyadicAblation {
    pub source: DyadicRouterSource,
    pub gqa: DyadicGqaPool,
    pub norm: DyadicScoreNorm,
    pub drop_forest: bool,
}

#[derive(Default)]
pub(super) struct FloatRouterCache {
    blk_mean_blocks: usize,
    blk_mean: Vec<f32>, // [hkv, blocks, dim]
    sub16_blocks: usize,
    sub16: Vec<f32>, // [hkv, blocks, 4, dim]
}

impl FloatRouterCache {
    pub(super) fn ensure_blk_mean(&mut self, k: &SealedPlane, blocks: usize) -> Result<&[f32]> {
        let hkv = k.blk_mean.shape()[1];
        let dim = k.blk_mean.shape()[3];
        if self.blk_mean_blocks == blocks {
            return Ok(&self.blk_mean);
        }
        if self.blk_mean_blocks > blocks {
            self.blk_mean_blocks = 0;
            self.blk_mean.clear();
        }
        let start = self.blk_mean_blocks;
        let slice = k.blk_mean.try_slice(2, start, blocks)?.try_contiguous()?;
        crate::eval(&[&slice])?;
        let added = slice.to_vec()?;
        let new_count = blocks - start;
        if start == 0 {
            self.blk_mean = added;
        } else {
            let mut next = vec![0.0f32; hkv * blocks * dim];
            for h in 0..hkv {
                let dst = &mut next[h * blocks * dim..(h + 1) * blocks * dim];
                dst[..start * dim].copy_from_slice(&self.blk_mean[h * start * dim..(h + 1) * start * dim]);
                dst[start * dim..].copy_from_slice(&added[h * new_count * dim..(h + 1) * new_count * dim]);
            }
            self.blk_mean = next;
        }
        self.blk_mean_blocks = blocks;
        Ok(&self.blk_mean)
    }

    pub(super) fn ensure_sub16(&mut self, k: &SealedPlane, layer: u32, blocks: usize) -> Result<&[f32]> {
        self.ensure_blk_mean(k, blocks)?;
        let hkv = k.blk_mean.shape()[1];
        let dim = k.blk_mean.shape()[3];
        if self.sub16_blocks == blocks {
            return Ok(&self.sub16);
        }
        if self.sub16_blocks > blocks {
            self.sub16_blocks = 0;
            self.sub16.clear();
        }
        let start = self.sub16_blocks;
        let new_count = blocks - start;
        let qs_arr = k.qs.try_slice(2, start * SEAL_ROWS, blocks * SEAL_ROWS)?.try_contiguous()?;
        let meta_arr = k.meta.try_slice(2, start * SEAL_ROWS, blocks * SEAL_ROWS)?.try_contiguous()?;
        crate::eval(&[&qs_arr, &meta_arr])?;
        let qs = qs_arr.to_bits()?;
        let meta = meta_arr.to_bits()?;
        let groups = dim / BLOCK;
        let words = k.width.words();
        let width = k.width;
        let blk_mean = &self.blk_mean;
        // Linearity of H64^{-1}: mean_{j in 16} (H64^{-1}(r_j) + mu) = H64^{-1}(mean_j r_j) + mu.
        let mut added = vec![0.0f32; hkv * new_count * 4 * dim];
        let total_jobs = hkv * new_count;
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(total_jobs.max(1));
        let per_thread = total_jobs.div_ceil(threads);
        let masks: Vec<u64> = (0..hkv)
            .flat_map(|h| (0..groups).map(move |g| tq4::sign_mask(u64::from(layer), h as u64, g as u64, false)))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::InvalidArgument)?;
        std::thread::scope(|scope| {
            for (t, chunk) in added.chunks_mut(per_thread * 4 * dim).enumerate() {
                let job0 = t * per_thread;
                let masks = &masks;
                let qs = &qs;
                let meta = &meta;
                scope.spawn(move || {
                    for (local, out_blk) in chunk.chunks_exact_mut(4 * dim).enumerate() {
                        let job = job0 + local;
                        let h = job / new_count;
                        let rel_b = job % new_count;
                        let b = start + rel_b;
                        let mean_row = &blk_mean[(h * blocks + b) * dim..(h * blocks + b + 1) * dim];
                        let cells_per_blk = SEAL_ROWS * groups;
                        let blk_cell0 = (h * new_count + rel_b) * cells_per_blk;
                        for (m, sub_out) in out_blk.chunks_exact_mut(dim).enumerate() {
                            let row0 = m * 16;
                            for g in 0..groups {
                                let mut avg_rot = [0.0f32; BLOCK];
                                for j in row0..row0 + 16 {
                                    let idx = blk_cell0 + j * groups + g;
                                    let mut packed = [0u32; QS_WORDS_PER_BLOCK];
                                    packed[..words].copy_from_slice(&qs[idx * words..(idx + 1) * words]);
                                    let scale_bits = meta[idx] as u16;
                                    for (c, dst) in avg_rot.iter_mut().enumerate() {
                                        *dst += width.decode(&packed, scale_bits, c);
                                    }
                                }
                                for v in &mut avg_rot {
                                    *v *= 1.0 / 16.0;
                                }
                                let decoded = tq4::h64_inverse(&avg_rot, masks[h * groups + g]);
                                let g0 = g * BLOCK;
                                for c in 0..BLOCK {
                                    sub_out[g0 + c] = decoded[c] + mean_row[g0 + c];
                                }
                            }
                        }
                    }
                });
            }
        });
        if start == 0 {
            self.sub16 = added;
        } else {
            let mut next = vec![0.0f32; hkv * blocks * 4 * dim];
            for h in 0..hkv {
                let dst = &mut next[h * blocks * 4 * dim..(h + 1) * blocks * 4 * dim];
                dst[..start * 4 * dim]
                    .copy_from_slice(&self.sub16[h * start * 4 * dim..(h + 1) * start * 4 * dim]);
                dst[start * 4 * dim..]
                    .copy_from_slice(&added[h * new_count * 4 * dim..(h + 1) * new_count * 4 * dim]);
            }
            self.sub16 = next;
        }
        self.sub16_blocks = blocks;
        Ok(&self.sub16)
    }
}

impl KvCache {
    #[doc(hidden)]
    pub fn set_dyadic_ablation(&mut self, cfg: Option<DyadicAblation>) {
        if let Some(d) = &mut self.dyadic {
            d.ablation = cfg;
        }
    }
}

pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (ac, _) = a.as_chunks::<4>();
    let (bc, _) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        s0 = x[0].mul_add(y[0], s0);
        s1 = x[1].mul_add(y[1], s1);
        s2 = x[2].mul_add(y[2], s2);
        s3 = x[3].mul_add(y[3], s3);
    }
    (s0 + s1) + (s2 + s3)
}

pub(super) fn resident_lse_per_q(
    k: &SealedPlane,
    q_post: &[f32],
    hkv: usize,
    gqa: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let sinks_arr = k.sinks.try_contiguous()?;
    let tail_arr = if k.tail_len > 0 {
        Some(k.tail.try_slice(2, 0, k.tail_len)?.try_contiguous()?)
    } else {
        None
    };
    if let Some(t) = &tail_arr {
        crate::eval(&[&sinks_arr, t])?;
    } else {
        crate::eval(&[&sinks_arr])?;
    }
    let sinks = sinks_arr.to_vec()?;
    let tail = match &tail_arr {
        Some(t) => t.to_vec()?,
        None => Vec::new(),
    };
    let mut out = vec![f32::NEG_INFINITY; hkv * gqa];
    for h in 0..hkv {
        let s_rows = &sinks[h * SINK_ROWS * dim..(h + 1) * SINK_ROWS * dim];
        let t_rows = if k.tail_len > 0 {
            &tail[h * k.tail_len * dim..(h + 1) * k.tail_len * dim]
        } else {
            &[]
        };
        for slot in 0..gqa {
            let qh = h * gqa + slot;
            let q = &q_post[qh * dim..(qh + 1) * dim];
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(SINK_ROWS + k.tail_len);
            for row in s_rows.chunks_exact(dim).chain(t_rows.chunks_exact(dim)) {
                let s = dot_f32(q, row) * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let sum_e: f64 = scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
            out[qh] = (f64::from(max_s) + sum_e.ln()) as f32;
        }
    }
    Ok(out)
}

pub(super) fn score_heads_blk64(
    q_post: &[f32],
    blk_mean: &[f32],
    hkv: usize,
    gqa: usize,
    blocks: usize,
    dim: usize,
    scale: f32,
) -> Vec<f32> {
    let hq = hkv * gqa;
    let mut scores = vec![0.0f32; hq * blocks];
    std::thread::scope(|scope| {
        for (qh, out_row) in scores.chunks_exact_mut(blocks).enumerate() {
            let h = qh / gqa;
            let q = &q_post[qh * dim..(qh + 1) * dim];
            let means = &blk_mean[h * blocks * dim..(h + 1) * blocks * dim];
            scope.spawn(move || {
                for (b, m) in means.chunks_exact(dim).enumerate() {
                    out_row[b] = dot_f32(q, m) * scale;
                }
            });
        }
    });
    scores
}

pub(super) fn score_heads_sub16(
    q_post: &[f32],
    sub16: &[f32],
    hkv: usize,
    gqa: usize,
    blocks: usize,
    dim: usize,
    scale: f32,
) -> Vec<f32> {
    let hq = hkv * gqa;
    let mut scores = vec![0.0f32; hq * blocks];
    std::thread::scope(|scope| {
        for (qh, out_row) in scores.chunks_exact_mut(blocks).enumerate() {
            let h = qh / gqa;
            let q = &q_post[qh * dim..(qh + 1) * dim];
            let subs = &sub16[h * blocks * 4 * dim..(h + 1) * blocks * 4 * dim];
            scope.spawn(move || {
                for (b, blk_subs) in subs.chunks_exact(4 * dim).enumerate() {
                    let mut best = f32::NEG_INFINITY;
                    for m in blk_subs.chunks_exact(dim) {
                        best = best.max(dot_f32(q, m) * scale);
                    }
                    out_row[b] = best;
                }
            });
        }
    });
    scores
}

pub(super) fn select_top_k(scores: &[f32], k: usize) -> Vec<usize> {
    let blocks = scores.len();
    if k == 0 || k >= blocks {
        return (0..blocks.min(k)).collect();
    }
    let mut idx: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    idx.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut out: Vec<usize> = idx[..k].iter().map(|&(b, _)| b).collect();
    out.sort_unstable();
    out
}

pub(super) fn aggregate_group_scores(
    head_scores: &[f32],
    resident_lse: &[f32],
    qh_range: std::ops::Range<usize>,
    blocks: usize,
    norm: DyadicScoreNorm,
    sub_len: usize,
) -> Vec<f32> {
    let g_len = qh_range.len();
    if g_len == 1 {
        let qh = qh_range.start;
        return head_scores[qh * blocks..(qh + 1) * blocks].to_vec();
    }
    match norm {
        DyadicScoreNorm::RawMean => {
            let mut out = vec![0.0f32; blocks];
            for qh in qh_range {
                let row = &head_scores[qh * blocks..(qh + 1) * blocks];
                for b in 0..blocks {
                    out[b] += row[b];
                }
            }
            let inv = 1.0 / g_len as f32;
            for v in &mut out {
                *v *= inv;
            }
            out
        }
        DyadicScoreNorm::RawMax => {
            let mut out = vec![f32::NEG_INFINITY; blocks];
            for qh in qh_range {
                let row = &head_scores[qh * blocks..(qh + 1) * blocks];
                for b in 0..blocks {
                    out[b] = out[b].max(row[b]);
                }
            }
            out
        }
        DyadicScoreNorm::CenteredMax => {
            let mut out = vec![f32::NEG_INFINITY; blocks];
            for qh in qh_range {
                let row = &head_scores[qh * blocks..(qh + 1) * blocks];
                let mean = (row.iter().map(|&x| f64::from(x)).sum::<f64>() / blocks as f64) as f32;
                for b in 0..blocks {
                    out[b] = out[b].max(row[b] - mean);
                }
            }
            out
        }
        DyadicScoreNorm::LseMax { add_log_len } => {
            let bias = if add_log_len { (sub_len as f32).ln() } else { 0.0 };
            let mut out = vec![f32::NEG_INFINITY; blocks];
            for qh in qh_range {
                let row = &head_scores[qh * blocks..(qh + 1) * blocks];
                let mut m = resident_lse[qh];
                for &s in row {
                    m = m.max(s + bias);
                }
                let mut z = f64::from(resident_lse[qh] - m).exp();
                for &s in row {
                    z += f64::from((s + bias) - m).exp();
                }
                let lse = (f64::from(m) + z.ln()) as f32;
                for b in 0..blocks {
                    out[b] = out[b].max((row[b] + bias) - lse);
                }
            }
            out
        }
    }
}

fn pack_route(hkv: usize, selected_per_kv: &[Vec<usize>], k: usize) -> Result<Array> {
    let stride = HEADER + k;
    let mut out = vec![0u32; hkv * stride];
    for (h, sel) in selected_per_kv.iter().enumerate() {
        let row = &mut out[h * stride..(h + 1) * stride];
        for (dst, &id) in row[HEADER..].iter_mut().zip(sel) {
            *dst = u32_of(id, "dyadic selected block")?;
        }
    }
    Array::from_indices(&out, &[hkv, stride], Device::Gpu)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ablated_decode(
    state: &mut DyadicLayerState,
    planes: (&KvPlane, &KvPlane),
    pre: &Array,
    q_post: &Array,
    (position, scale): (u32, f32),
    committed: (&KvPlane, &KvPlane),
    prior: Option<&Array>,
    ablation: DyadicAblation,
) -> Result<(Array, Array)> {
    let rows = Rows::new(state, planes.0, planes.1, position as usize + 1, Device::Gpu)?;
    let committed_rows = Rows::new(state, committed.0, committed.1, position as usize, Device::Gpu)?;
    state.rope.check_position(position)?;
    let dim = state.rope.dim();
    let hkv = state.routes.len();
    let heads = pre.shape()[1];
    let gqa = heads / hkv;
    let blocks = rows.k.sealed_len / SEAL_ROWS;
    let k = state.config.top_k.min(blocks);
    let need_sync = !ablation.drop_forest
        || matches!(ablation.source, DyadicRouterSource::SimHash | DyadicRouterSource::SimHashNoLru);
    if need_sync {
        if blocks > state.sketches.blocks() {
            state.gpu_moments = None;
            state.gpu_sketches = None;
            state.gpu_layout = None;
        }
        state.sync_gpu(&committed_rows, blocks)?;
    }

    let group_size = match ablation.gqa {
        DyadicGqaPool::KvHead => gqa,
        DyadicGqaPool::Group4 => 4.min(gqa),
        DyadicGqaPool::PerQuery => 1,
    };
    if !gqa.is_multiple_of(group_size) {
        return Err(Error::InvalidArgument(format!("gqa {gqa} not divisible by group_size {group_size}")));
    }
    let groups_per_kv = gqa / group_size;
    let mut routes_by_group: Vec<Array> = Vec::with_capacity(groups_per_kv);
    match ablation.source {
        DyadicRouterSource::SimHash | DyadicRouterSource::SimHashNoLru => {
            let pre_c = pre.try_contiguous()?;
            crate::eval(&[&pre_c])?;
            let q_vec = pre_c.to_vec()?;
            let prev_bits = match prior.filter(|a| a.is_evaluated()) {
                Some(p) => Some(p.to_bits()?),
                None => None,
            };
            let prev_stride = prior.map_or(HEADER, |p| p.shape()[1]);
            let use_lru = ablation.source == DyadicRouterSource::SimHash;
            for gi in 0..groups_per_kv {
                let mut per_kv = Vec::with_capacity(hkv);
                let mut updated = Vec::with_capacity(hkv);
                for h in 0..hkv {
                    let mut lru = if use_lru && gi == 0 {
                        prev_bits.as_ref().map_or_else(LruRouteState::default, |pb| {
                            LruRouteState::read(&pb[h * prev_stride..h * prev_stride + HEADER])
                        })
                    } else {
                        LruRouteState::default()
                    };
                    let s0 = gi * group_size;
                    let signs: Vec<Vec<u32>> = (s0..s0 + group_size)
                        .map(|slot| {
                            let qh = h * gqa + slot;
                            sketch(&state.rope, &q_vec[qh * dim..(qh + 1) * dim])
                        })
                        .collect();
                    let sel = lru.select(&state.sketches, h, &signs, dim, k);
                    if use_lru && gi == 0 {
                        lru.record(&sel, blocks);
                    }
                    per_kv.push(sel);
                    updated.push(lru);
                }
                let stride = HEADER + k;
                let mut packed = vec![0u32; hkv * stride];
                for (h, (sel, lru)) in per_kv.iter().zip(&updated).enumerate() {
                    let row = &mut packed[h * stride..(h + 1) * stride];
                    lru.write(&mut row[..HEADER]);
                    for (dst, &id) in row[HEADER..].iter_mut().zip(sel) {
                        *dst = u32_of(id, "dyadic selected block")?;
                    }
                }
                routes_by_group.push(Array::from_indices(&packed, &[hkv, stride], Device::Gpu)?);
            }
        }
        DyadicRouterSource::BlkMean64 | DyadicRouterSource::SubMean16 => {
            let q_c = q_post.try_contiguous()?;
            crate::eval(&[&q_c])?;
            let q_vec = q_c.to_vec()?;
            let res_lse = if matches!(ablation.norm, DyadicScoreNorm::LseMax { .. }) && group_size > 1 {
                resident_lse_per_q(rows.k, &q_vec, hkv, gqa, dim, scale)?
            } else {
                vec![f32::NEG_INFINITY; heads]
            };
            let (head_scores, sub_len) = match ablation.source {
                DyadicRouterSource::BlkMean64 => {
                    let means = state.float_cache.ensure_blk_mean(committed_rows.k, blocks)?;
                    (score_heads_blk64(&q_vec, means, hkv, gqa, blocks, dim, scale), 64usize)
                }
                DyadicRouterSource::SubMean16 => {
                    let subs = state.float_cache.ensure_sub16(committed_rows.k, state.layer, blocks)?;
                    (score_heads_sub16(&q_vec, subs, hkv, gqa, blocks, dim, scale), 16usize)
                }
                _ => unreachable!(),
            };
            for gi in 0..groups_per_kv {
                let mut per_kv = Vec::with_capacity(hkv);
                for h in 0..hkv {
                    let q0 = h * gqa + gi * group_size;
                    let g_scores = aggregate_group_scores(
                        &head_scores, &res_lse, q0..q0 + group_size, blocks, ablation.norm, sub_len,
                    );
                    per_kv.push(select_top_k(&g_scores, k));
                }
                routes_by_group.push(pack_route(hkv, &per_kv, k)?);
            }
        }
    }

    let params = Attention {
        scale: scale.to_bits(),
        layer: state.layer,
        offset: position,
        sealed: u32_of(rows.k.sealed_len, "dyadic sealed rows")?,
        fresh_start: 0,
        k_width: rows.k.width,
        v_width: rows.v.width,
        relative: false,
        gated: false,
        fast: true,
        rotary_half_plus_one: 0,
    };
    let pre_c = pre.try_contiguous()?;
    let mut sub_outs = Vec::with_capacity(groups_per_kv);
    for (gi, route) in routes_by_group.iter().enumerate() {
        let q_sub = if groups_per_kv == 1 {
            pre_c.clone()
        } else {
            let mut parts = Vec::with_capacity(hkv);
            for h in 0..hkv {
                let q0 = h * gqa + gi * group_size;
                parts.push(pre_c.try_slice(1, q0, q0 + group_size)?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 1)?.try_contiguous()?
        };
        let out_g = state.encode_attend_with_route(
            &rows, q_sub, route.clone(), blocks, k, params, ablation.drop_forest,
        )?;
        sub_outs.push(out_g);
    }
    let out = if groups_per_kv == 1 {
        sub_outs.pop().ok_or_else(|| Error::Internal("missing sub_out".into()))?
    } else {
        let mut reordered = Vec::with_capacity(hkv * groups_per_kv);
        for h in 0..hkv {
            for out_g in &sub_outs {
                reordered.push(out_g.try_slice(1, h * group_size, (h + 1) * group_size)?);
            }
        }
        let refs: Vec<&Array> = reordered.iter().collect();
        Array::try_concatenate(&refs, 1)?
    };
    let route_ret = routes_by_group.into_iter().next().ok_or_else(|| Error::Internal("missing route".into()))?;
    Ok((out, route_ret))
}
