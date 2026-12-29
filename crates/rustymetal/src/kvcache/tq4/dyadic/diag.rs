//! Exact CPU TQ4 oracle block-mass and router-rank diagnostic at target decode positions.
//!
//! Hidden from the stable public API and zero-cost when unset.

use super::ablation::{
    DyadicScoreNorm, aggregate_group_scores, dot_f32, resident_lse_per_q, score_heads_blk64,
    score_heads_sub16,
};
use super::attention::{Rows, dirichlet};
use super::route_ops::HEADER;
use super::routing::{LruRouteState, sketch};
use super::{DyadicDeltaMode, DyadicLayerState, DyadicRope};
use crate::kvcache::{KvCache, KvPlane};
use crate::{Array, Device, Error, Result};
use reference::tq4::{self, BLOCK, QS_WORDS_PER_BLOCK, SEAL_ROWS, SINK_ROWS};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct DyadicDiagConfig {
    pub positions: Vec<usize>,
    pub out_path: PathBuf,
}

impl KvCache {
    #[doc(hidden)]
    pub fn set_dyadic_diag(&mut self, cfg: Option<DyadicDiagConfig>) {
        if let Some(d) = &mut self.dyadic {
            d.diag = cfg;
        }
    }
}

struct HeadDiag {
    m_sink: f64,
    m_tail: f64,
    blk_mass: Vec<(usize, f64)>,
    anchor: (f32, f32),
}

fn rank_in(scores: &[f32], target: usize) -> usize {
    let t = scores[target];
    1 + scores.iter().filter(|&&s| s > t).count()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_oracle_diag(
    state: &mut DyadicLayerState,
    consumer: usize,
    donor: usize,
    pos: usize,
    planes: (&KvPlane, &KvPlane),
    pre: &Array,
    q_post: &Array,
    scale: f32,
    route_gpu: &Array,
    prior_route: Option<&Array>,
    diag: &DyadicDiagConfig,
) -> Result<()> {
    let rows = Rows::new(state, planes.0, planes.1, pos + 1, Device::Gpu)?;
    let dim = state.rope.dim();
    let hkv = state.routes.len();
    let heads = q_post.shape()[1];
    let gqa = heads / hkv;
    let blocks = rows.k.sealed_len / SEAL_ROWS;
    let k_plane = rows.k;
    let layer = state.layer;

    let q_c = q_post.try_contiguous()?;
    let pre_c = pre.try_contiguous()?;
    let sinks_arr = k_plane.sinks.try_contiguous()?;
    let tail_arr = if k_plane.tail_len > 0 {
        Some(k_plane.tail.try_slice(2, 0, k_plane.tail_len)?.try_contiguous()?)
    } else {
        None
    };
    let qs_arr = k_plane.qs.try_slice(2, 0, blocks * SEAL_ROWS)?.try_contiguous()?;
    let meta_arr = k_plane.meta.try_slice(2, 0, blocks * SEAL_ROWS)?.try_contiguous()?;
    if let Some(t) = &tail_arr {
        crate::eval(&[&q_c, &pre_c, &sinks_arr, t, &qs_arr, &meta_arr, route_gpu])?;
    } else {
        crate::eval(&[&q_c, &pre_c, &sinks_arr, &qs_arr, &meta_arr, route_gpu])?;
    }
    let q_vec = q_c.to_vec()?;
    let pre_vec = pre_c.to_vec()?;
    let sinks = sinks_arr.to_vec()?;
    let tail = match &tail_arr {
        Some(t) => t.to_vec()?,
        None => Vec::new(),
    };
    let qs = qs_arr.to_bits()?;
    let meta = meta_arr.to_bits()?;
    let route_bits = route_gpu.to_bits()?;
    let route_stride = route_gpu.shape()[1];
    let prior_bits = match prior_route.filter(|a| a.is_evaluated()) {
        Some(p) => Some((p.to_bits()?, p.shape()[1])),
        None => None,
    };

    let sub16_vec = state.float_cache.ensure_sub16(k_plane, layer, blocks)?.to_vec();
    let blk_mean_vec = state.float_cache.ensure_blk_mean(k_plane, blocks)?.to_vec();
    let res_lse = resident_lse_per_q(k_plane, &q_vec, hkv, gqa, dim, scale)?;
    let blk64_scores = score_heads_blk64(&q_vec, &blk_mean_vec, hkv, gqa, blocks, dim, scale);
    let sub16_scores = score_heads_sub16(&q_vec, &sub16_vec, hkv, gqa, blocks, dim, scale);

    let groups = dim / BLOCK;
    let words = k_plane.width.words();
    let width = k_plane.width;
    let masks: Vec<u64> = (0..hkv)
        .flat_map(|h| (0..groups).map(move |g| tq4::sign_mask(u64::from(layer), h as u64, g as u64, false)))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Error::InvalidArgument)?;
    let mut q_rot = vec![0.0f32; heads * dim];
    for qh in 0..heads {
        let h = qh / gqa;
        for g in 0..groups {
            let mut blk = [0.0f32; BLOCK];
            blk.copy_from_slice(&q_vec[qh * dim + g * BLOCK..qh * dim + (g + 1) * BLOCK]);
            let rot = tq4::h64_forward(&blk, masks[h * groups + g]);
            q_rot[qh * dim + g * BLOCK..qh * dim + (g + 1) * BLOCK].copy_from_slice(&rot);
        }
    }

    let mut head_diags: Vec<HeadDiag> = Vec::with_capacity(heads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(heads);
        for qh in 0..heads {
            let h = qh / gqa;
            let q = &q_vec[qh * dim..(qh + 1) * dim];
            let qr = &q_rot[qh * dim..(qh + 1) * dim];
            let s_rows = &sinks[h * SINK_ROWS * dim..(h + 1) * SINK_ROWS * dim];
            let t_rows = if k_plane.tail_len > 0 {
                &tail[h * k_plane.tail_len * dim..(h + 1) * k_plane.tail_len * dim]
            } else {
                &[]
            };
            let means = &blk_mean_vec[h * blocks * dim..(h + 1) * blocks * dim];
            let qs = &qs;
            let meta = &meta;
            handles.push(scope.spawn(move || {
                let mut sink_scores = [0.0f32; SINK_ROWS];
                let mut max_s = f32::NEG_INFINITY;
                for (i, row) in s_rows.chunks_exact(dim).enumerate() {
                    let s = dot_f32(q, row) * scale;
                    sink_scores[i] = s;
                    max_s = max_s.max(s);
                }
                let mut tail_scores = Vec::with_capacity(k_plane.tail_len);
                for row in t_rows.chunks_exact(dim) {
                    let s = dot_f32(q, row) * scale;
                    tail_scores.push(s);
                    max_s = max_s.max(s);
                }
                let anchor_max = max_s;
                let anchor_mass: f32 = sink_scores
                    .iter()
                    .chain(&tail_scores)
                    .map(|&s| (s - anchor_max).exp())
                    .sum();
                let mut blk_max = vec![f32::NEG_INFINITY; blocks];
                let mut blk_sum_rel = vec![0.0f64; blocks];
                let cells_per_blk = SEAL_ROWS * groups;
                for b in 0..blocks {
                    let bias = dot_f32(q, &means[b * dim..(b + 1) * dim]);
                    let mut bm = f32::NEG_INFINITY;
                    let mut bscores = [0.0f32; SEAL_ROWS];
                    let blk_cell0 = (h * blocks + b) * cells_per_blk;
                    for (j, slot_score) in bscores.iter_mut().enumerate() {
                        let mut d = bias;
                        for g in 0..groups {
                            let idx = blk_cell0 + j * groups + g;
                            let mut packed = [0u32; QS_WORDS_PER_BLOCK];
                            packed[..words].copy_from_slice(&qs[idx * words..(idx + 1) * words]);
                            let sb = meta[idx] as u16;
                            let qrg = &qr[g * BLOCK..(g + 1) * BLOCK];
                            let mut acc = 0.0f32;
                            for (c, &qv) in qrg.iter().enumerate() {
                                acc += qv * width.decode(&packed, sb, c);
                            }
                            d += acc;
                        }
                        let sc = d * scale;
                        *slot_score = sc;
                        bm = bm.max(sc);
                    }
                    let sum_e: f64 = bscores.iter().map(|&s| f64::from(s - bm).exp()).sum();
                    blk_max[b] = bm;
                    blk_sum_rel[b] = sum_e;
                    max_s = max_s.max(bm);
                }
                let sink_mass: f64 = sink_scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
                let tail_mass: f64 = tail_scores.iter().map(|&s| f64::from(s - max_s).exp()).sum();
                let mut blk_mass: Vec<(usize, f64)> = (0..blocks)
                    .map(|b| (b, blk_sum_rel[b] * f64::from(blk_max[b] - max_s).exp()))
                    .collect();
                let total = sink_mass + tail_mass + blk_mass.iter().map(|(_, m)| *m).sum::<f64>();
                let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
                for (_, m) in &mut blk_mass {
                    *m *= inv;
                }
                HeadDiag {
                    m_sink: sink_mass * inv,
                    m_tail: tail_mass * inv,
                    blk_mass,
                    anchor: (anchor_max, anchor_mass),
                }
            }));
        }
        for hnd in handles {
            if let Ok(v) = hnd.join() {
                head_diags.push(v);
            }
        }
    });

    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&diag.out_path)
        .map_err(|e| Error::Io(format!("open diag out {}: {e}", diag.out_path.display())))?;
    let has_sketches = state.sketches.blocks() == blocks;
    let q_signs: Vec<Vec<u32>> = (0..heads)
        .map(|qh| sketch(&state.rope, &pre_vec[qh * dim..(qh + 1) * dim]))
        .collect();
    for h in 0..hkv {
        let sel_slice = &route_bits[h * route_stride + HEADER..(h + 1) * route_stride];
        let sel_set: std::collections::HashSet<usize> = sel_slice.iter().map(|&x| x as usize).collect();
        let lru = prior_bits.as_ref().map_or_else(LruRouteState::default, |(pb, st)| {
            LruRouteState::read(&pb[h * st..h * st + HEADER])
        });
        let gqa_blk64_lse = aggregate_group_scores(
            &blk64_scores, &res_lse, h * gqa..(h + 1) * gqa, blocks,
            DyadicScoreNorm::LseMax { add_log_len: false }, 64,
        );
        let gqa_sub16_lse = aggregate_group_scores(
            &sub16_scores, &res_lse, h * gqa..(h + 1) * gqa, blocks,
            DyadicScoreNorm::LseMax { add_log_len: false }, 16,
        );
        let (sim_gqa_raw, sim_gqa_lru) = if has_sketches {
            let mut raw = vec![0.0f32; blocks];
            let mut with_lru = vec![0.0f32; blocks];
            let lambda = lru.lambda(dim);
            for b in 0..blocks {
                let key = state.sketches.get(b, h);
                let dist = (0..gqa)
                    .map(|s| {
                        q_signs[h * gqa + s]
                            .iter()
                            .zip(key)
                            .map(|(a, k)| (a ^ k).count_ones())
                            .sum::<u32>()
                    })
                    .min()
                    .unwrap_or(dim as u32);
                let ag = (dim as i32 - 2 * dist as i32) as f32;
                raw[b] = ag;
                with_lru[b] = ag + if lru.contains(b) { lambda } else { 0.0 };
            }
            (Some(raw), Some(with_lru))
        } else {
            (None, None)
        };
        for slot in 0..gqa {
            let qh = h * gqa + slot;
            let HeadDiag { m_sink, m_tail, ref blk_mass, anchor } = head_diags[qh];
            let m_sel: f64 = blk_mass.iter().filter(|(b, _)| sel_set.contains(b)).map(|(_, m)| *m).sum();
            let m_missed = (1.0 - m_sink - m_tail - m_sel).max(0.0);
            let mut top8 = blk_mass.clone();
            top8.sort_by(|a, b| b.1.total_cmp(&a.1));
            top8.truncate(8);
            let sim_self: Option<Vec<f32>> = has_sketches.then(|| {
                (0..blocks)
                    .map(|b| {
                        let key = state.sketches.get(b, h);
                        let dist: u32 = q_signs[qh].iter().zip(key).map(|(a, k)| (a ^ k).count_ones()).sum();
                        (dim as i32 - 2 * dist as i32) as f32
                    })
                    .collect()
            });
            let self_blk64 = &blk64_scores[qh * blocks..(qh + 1) * blocks];
            let self_sub16 = &sub16_scores[qh * blocks..(qh + 1) * blocks];
            let top8_json: Vec<String> = top8
                .iter()
                .map(|&(b, mass)| {
                    let rs = sim_self.as_ref().map_or(0, |v| rank_in(v, b));
                    let rg = sim_gqa_raw.as_ref().map_or(0, |v| rank_in(v, b));
                    let rl = sim_gqa_lru.as_ref().map_or(0, |v| rank_in(v, b));
                    format!(
                        r#"{{"b":{b},"m":{mass:.5},"r_sim_self":{rs},"r_sim_gqa":{rg},"r_sim_lru":{rl},"in_lru":{},"r_b64_self":{},"r_b64_lse":{},"r_s16_self":{},"r_s16_lse":{},"sel":{}}}"#,
                        lru.contains(b),
                        rank_in(self_blk64, b),
                        rank_in(&gqa_blk64_lse, b),
                        rank_in(self_sub16, b),
                        rank_in(&gqa_sub16_lse, b),
                        sel_set.contains(&b),
                    )
                })
                .collect();
            let node_peaks = summarize_node_corrections(
                &state.nodes, &state.rope, &pre_vec[qh * dim..(qh + 1) * dim],
                h, pos as f32, scale, anchor, state.config.delta_mode(),
                state.config.delta_max(), state.config.tau_mass(),
            );
            writeln!(
                f,
                r#"{{"pos":{pos},"consumer":{consumer},"donor":{donor},"kv":{h},"qh":{qh},"m_sink":{m_sink:.5},"m_tail":{m_tail:.5},"m_sel":{m_sel:.5},"m_missed":{m_missed:.5},"anchor_max":{:.3},"anchor_mass":{:.3},"top8":[{}],"nodes":[{}]}}"#,
                anchor.0,
                anchor.1,
                top8_json.join(","),
                node_peaks.join(","),
            )
            .map_err(|e| Error::Io(format!("write diag out: {e}")))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn summarize_node_corrections(
    nodes: &[super::moments::DyadicSummaryNode],
    rope: &DyadicRope,
    q_pre: &[f32],
    head: usize,
    pos: f32,
    scale: f32,
    anchor: (f32, f32),
    mode: DyadicDeltaMode,
    delta_max: f32,
    tau_mass: f32,
) -> Vec<String> {
    let dim = rope.dim();
    let mut rotated = vec![0.0f32; dim];
    nodes
        .iter()
        .map(|node| {
            let m = &node.heads[head];
            let kept = m.mass as f32;
            let mut key = m.key.clone();
            let mut var: Vec<f32> = m.key_m2.iter().map(|&v| v.max(0.0) / kept).collect();
            for (a, b, theta) in rope.pairs() {
                let g = dirichlet(m.mass, theta);
                if mode == DyadicDeltaMode::PhaseSmooth && theta != 0.0 {
                    let e = key[a] * key[a] + key[b] * key[b];
                    let extra = 0.5 * (1.0 - g * g).max(0.0) * e;
                    var[a] += extra;
                    var[b] += extra;
                }
                key[a] *= g;
                key[b] *= g;
            }
            rotated.copy_from_slice(q_pre);
            rope.rotate(&mut rotated, pos - m.position);
            let ds = dot_f32(&rotated, &key) * scale;
            let dq: f32 = rotated.iter().zip(&var).map(|(&q, &v)| q * q * v).sum();
            let raw_corr = 0.5 * scale * scale * dq;
            let s1 = ds + kept.ln();
            let m_ref = anchor.0.max(s1);
            let e_anc = anchor.1 * (anchor.0 - m_ref).exp();
            let e_sum = (s1 - m_ref).exp();
            let w0 = e_sum / (e_anc + e_sum + 1e-20);
            let corr = match mode {
                DyadicDeltaMode::Off => 0.0,
                DyadicDeltaMode::DiagClamped => raw_corr.clamp(0.0, delta_max),
                DyadicDeltaMode::PhaseSmooth => raw_corr * (w0 / (w0 + tau_mass)),
            };
            format!(
                r#"{{"blks":{},"ds":{ds:.3},"s1":{s1:.3},"w0":{w0:.4},"corr":{corr:.3},"logit":{:.3}}}"#,
                node.blocks,
                s1 + corr
            )
        })
        .collect()
}
