use super::ablation::{
    DyadicScoreNorm, aggregate_group_scores, resident_lse_per_q, score_heads_sub16, select_top_k,
};
use super::moments::{DyadicSummaryNode, Moments};
use super::routing::{LruRouteState, sketch};
use super::sub16_ops::resolve_rgroup_size;
use super::{DyadicDeltaMode, DyadicLayerState, DyadicRouterMode, DyadicSparseConfig, route_ops};
use crate::kvcache::KvPlane;
use crate::kvcache::tq4::sealed::SealedPlane;
use crate::{Array, Device, Error, Result};
use reference::math::{exp_f32, log_f32};
use reference::ops::{add, div, fma, mul, rsqrt, sub};
use reference::rope::{SIN_COS_MAX_ARG, sin_cos_f64};
use reference::tq4::{self, BLOCK, QS_WORDS_PER_BLOCK, SEAL_ROWS, SINK_ROWS};

/// Effective angular frequencies in radians per physical token, and the rotary pair layout.
pub struct DyadicRope {
    dim: usize,
    frequencies: Vec<f32>,
    interleaved: bool,
}

impl DyadicRope {
    /// Supply rotary frequencies after model-specific scaling. Features outside the
    /// rotary dimension pass through unchanged. An empty list specifies no rotation.
    pub fn try_new(dim: usize, frequencies: Vec<f32>, interleaved: bool) -> Result<Self> {
        if frequencies.len() > dim / 2 || frequencies.iter().any(|&x| !(0.0..std::f32::consts::TAU).contains(&x)) {
            return Err(Error::InvalidArgument("dyadic RoPE frequencies or dimensions are invalid".into()));
        }
        Ok(Self { dim, frequencies, interleaved })
    }

    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    pub(super) fn heap_bytes(&self) -> usize {
        self.frequencies.capacity() * size_of::<f32>()
    }

    pub(super) fn pairs(&self) -> impl Iterator<Item = (usize, usize, f32)> + '_ {
        self.frequencies.iter().enumerate().map(|(i, &theta)| {
            let (a, b) = if self.interleaved { (2 * i, 2 * i + 1) } else { (i, i + self.frequencies.len()) };
            (a, b, theta)
        })
    }

    pub(super) fn check_position(&self, pos: u32) -> Result<()> {
        if self.frequencies.iter().any(|&x| f64::from(mul(pos as f32, x)) > SIN_COS_MAX_ARG) {
            return Err(Error::Unsupported("dyadic RoPE position exceeds reference phase range".into()));
        }
        Ok(())
    }

    fn rotation(&self, offset: f32) -> impl Iterator<Item = (usize, usize, f32, f32)> + '_ {
        self.pairs().map(move |(a, b, theta)| {
            let (sin, cos) = sin_cos_f64(f64::from(mul(offset, theta)));
            (a, b, sin as f32, cos as f32)
        })
    }

    pub(super) fn rotate(&self, row: &mut [f32], offset: f32) {
        rotate(row, self.rotation(offset));
    }
}

fn rotate(row: &mut [f32], rotation: impl IntoIterator<Item = (usize, usize, f32, f32)>) {
    for (a, b, sin, cos) in rotation {
        let (x, y) = (row[a], row[b]);
        row[a] = sub(mul(x, cos), mul(y, sin));
        row[b] = add(mul(y, cos), mul(x, sin));
    }
}

pub(super) fn dirichlet(mass: usize, theta: f32) -> f32 {
    let phase = mul(mass as f32, theta);
    if mass <= 1 || phase.abs() < 1e-7 {
        return 1.0;
    }
    let (s, _) = sin_cos_f64(f64::from(mul(0.5, phase)));
    let (den, _) = sin_cos_f64(f64::from(mul(0.5, theta)));
    div(s as f32, mul(mass as f32, den as f32))
}

pub(super) struct Rows<'a> {
    pub(super) k: &'a SealedPlane,
    pub(super) v: &'a SealedPlane,
    layer: u32,
}

impl<'a> Rows<'a> {
    pub(super) fn new(
        state: &DyadicLayerState,
        k: &'a KvPlane,
        v: &'a KvPlane,
        len: usize,
        device: Device,
    ) -> Result<Self> {
        let unsupported = || {
            Error::Unsupported(
                match device {
                    Device::Cpu => "dyadic attention requires CPU sealed KV planes",
                    Device::Gpu => "dyadic attention requires GPU sealed KV planes",
                }
                .into(),
            )
        };
        let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (k, v) else {
            return Err(unsupported());
        };
        if k.rotary_half.is_some() || v.rotary_half.is_some() {
            return Err(Error::Unsupported("dyadic sparse attention does not support shared-plane sealed KV".into()));
        }
        if k.sinks.device() != device || v.sinks.device() != device {
            return Err(unsupported());
        }
        if k.sealed_len != v.sealed_len
            || k.tail_len != v.tail_len
            || !k.sealed_len.is_multiple_of(SEAL_ROWS)
            || len.saturating_sub(SINK_ROWS) != k.sealed_len + k.tail_len
            || [k, v].iter().any(|p| {
                p.sinks.shape() != [1, state.routes.len(), SINK_ROWS, state.rope.dim]
                    || p.blk_mean.shape().get(3) != Some(&state.rope.dim)
            })
        {
            return Err(Error::InvalidArgument("dyadic sealed KV prefix or geometry mismatch".into()));
        }
        Ok(Self { k, v, layer: state.layer })
    }

    fn dense(&self, head: usize, tail: bool, rows: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let read = |p: &SealedPlane| {
            let plane = if tail { &p.tail } else { &p.sinks };
            slice(plane, head, 0, rows)?.to_vec()
        };
        Ok((read(self.k)?, read(self.v)?))
    }

    pub(super) fn block(
        &self,
        head: usize,
        block: usize,
        rope: &DyadicRope,
        reject_nonfinite: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut k = reconstruct(self.k, self.layer, head, block, false)?;
        let v = reconstruct(self.v, self.layer, head, block, true)?;
        let start = DyadicLayerState::block_start(block);
        for (j, k) in k.chunks_exact_mut(rope.dim).enumerate() {
            rope.rotate(k, -((start + j) as f32));
        }
        if reject_nonfinite && k.iter().chain(&v).any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument("dyadic sealed rows must be finite".into()));
        }
        Ok((k, v))
    }
}

fn slice(array: &Array, head: usize, start: usize, count: usize) -> Result<Array> {
    array.try_slice(1, head, head + 1)?.try_slice(2, start, start + count)
}

fn reconstruct(plane: &SealedPlane, layer: u32, head: usize, block: usize, is_v: bool) -> Result<Vec<f32>> {
    let start = block * SEAL_ROWS;
    let qs = slice(&plane.qs, head, start, SEAL_ROWS)?.to_bits()?;
    let meta = slice(&plane.meta, head, start, SEAL_ROWS)?.to_bits()?;
    let mean = slice(&plane.blk_mean, head, block, 1)?.to_vec()?;
    unpack(plane, layer, head, is_v, &qs, &meta, &mean)
}

fn unpack(
    plane: &SealedPlane,
    layer: u32,
    head: usize,
    is_v: bool,
    qs: &[u32],
    meta: &[u32],
    mean: &[f32],
) -> Result<Vec<f32>> {
    let groups = mean.len() / BLOCK;
    let words = plane.width.words();
    let mut rows = vec![0.0; SEAL_ROWS * mean.len()];
    for (group, center) in mean.as_chunks::<BLOCK>().0.iter().enumerate() {
        let mask = tq4::sign_mask(u64::from(layer), head as u64, group as u64, is_v).map_err(Error::InvalidArgument)?;
        for (j, row) in rows.chunks_exact_mut(mean.len()).enumerate() {
            let index = j * groups + group;
            let mut packed = [0; QS_WORDS_PER_BLOCK];
            packed[..words].copy_from_slice(&qs[index * words..(index + 1) * words]);
            let rotated = std::array::from_fn(|c| plane.width.decode(&packed, meta[index] as u16, c));
            let decoded = tq4::h64_inverse(&rotated, mask);
            for (c, (&value, &mean)) in decoded.iter().zip(center).enumerate() {
                row[group * BLOCK + c] = add(value, mean);
            }
        }
    }
    Ok(rows)
}

const SLAB_BLOCKS: usize = 256;
const SLAB_BYTES: usize = 20 * 1024 * 1024;

struct Slab {
    qs: Vec<u32>,
    meta: Vec<u32>,
    means: Vec<f32>,
    blocks: usize,
}

impl Slab {
    fn slices(plane: &SealedPlane, start: usize, end: usize) -> Result<[Array; 3]> {
        Ok([
            plane
                .qs
                .try_slice(2, start * SEAL_ROWS, end * SEAL_ROWS)?
                .try_contiguous()?,
            plane
                .meta
                .try_slice(2, start * SEAL_ROWS, end * SEAL_ROWS)?
                .try_contiguous()?,
            plane.blk_mean.try_slice(2, start, end)?.try_contiguous()?,
        ])
    }

    fn read([qs, meta, means]: &[Array; 3]) -> Result<Self> {
        Ok(Self {
            qs: qs.to_bits()?,
            meta: meta.to_bits()?,
            means: means.to_vec()?,
            blocks: means.shape()[2],
        })
    }

    fn unpack(
        &self,
        plane: &SealedPlane,
        layer: u32,
        head: usize,
        block: usize,
        is_v: bool,
    ) -> Result<Vec<f32>> {
        let dim = plane.blk_mean.shape()[3];
        let row = head * self.blocks + block;
        let cells = SEAL_ROWS * dim / BLOCK;
        let words = cells * plane.width.words();
        unpack(
            plane,
            layer,
            head,
            is_v,
            &self.qs[row * words..(row + 1) * words],
            &self.meta[row * cells..(row + 1) * cells],
            &self.means[row * dim..(row + 1) * dim],
        )
    }
}

struct Softmax {
    max: f32,
    mass: f32,
    value: Vec<f32>,
}

impl Softmax {
    fn new(dim: usize) -> Self {
        Self { max: f32::NEG_INFINITY, mass: 0.0, value: vec![0.0; dim] }
    }

    fn push(&mut self, score: f32, count: usize, value: &[f32]) -> Result<()> {
        if !score.is_finite() || value.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument("dyadic attention requires finite scores and values".into()));
        }
        let max = self.max.max(score);
        let keep = exp_f32(sub(self.max, max));
        let weight = mul(count as f32, exp_f32(sub(score, max)));
        self.mass = add(weight, mul(keep, self.mass));
        for (acc, &v) in self.value.iter_mut().zip(value) {
            *acc = fma(weight, v, mul(keep, *acc));
        }
        self.max = max;
        Ok(())
    }
}

struct DecodeHead<'a> {
    rope: &'a DyadicRope,
    position: u32,
    scale: f32,
    config: DyadicSparseConfig,
    queries: &'a [f32],
    acc: Vec<Softmax>,
    anchors: Vec<(f32, f32)>,
    rotated: Vec<f32>,
}

impl DecodeHead<'_> {
    fn attend(&mut self, key: &[f32], value: &[f32], position: f32, mass: usize, variance: &[f32]) -> Result<()> {
        let dim = self.rope.dim;
        for (i, (q, acc)) in self.queries.chunks_exact(dim).zip(&mut self.acc).enumerate() {
            self.rotated.copy_from_slice(q);
            self.rope.rotate(&mut self.rotated, sub(self.position as f32, position));
            let dot = self.rotated.iter().zip(key).fold(0.0, |sum, (&q, &k)| fma(q, k, sum));
            let score = mul(dot, self.scale);
            let mut delta = 0.0;
            if !variance.is_empty() {
                let variance_sum = self.rotated.iter().zip(variance)
                    .fold(0.0, |sum, (&q, &var)| fma(mul(q, q), var, sum));
                let correction = mul(mul(0.5, mul(self.scale, self.scale)), variance_sum);
                delta = match self.config.delta_mode() {
                    DyadicDeltaMode::Off => 0.0,
                    DyadicDeltaMode::DiagClamped => correction.clamp(0.0, self.config.delta_max()),
                    DyadicDeltaMode::PhaseSmooth => mul(correction,
                        floor_mass_gate(self.anchors[i], add(score, log_f32(mass as f32)), self.config.tau_mass())),
                };
            }
            acc.push(add(score, delta), mass, value)?;
        }
        Ok(())
    }

    fn dense(&mut self, rows: &Rows<'_>, head: usize, tail: bool, start: usize, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (mut k, v) = rows.dense(head, tail, count)?;
        for (j, (k, v)) in k.chunks_exact_mut(self.rope.dim).zip(v.chunks_exact(self.rope.dim)).enumerate() {
            let position = (start + j) as f32;
            self.rope.rotate(k, -position);
            self.attend(k, v, position, 1, &[])?;
        }
        Ok(())
    }

    fn summary(&mut self, mut m: Moments) -> Result<()> {
        let mode = self.config.delta_mode();
        if mode != DyadicDeltaMode::Off {
            for var in &mut m.key_m2 {
                *var = div(var.max(0.0), m.mass as f32);
            }
        }
        for (a, b, theta) in self.rope.pairs() {
            let damping = dirichlet(m.mass, theta);
            if mode == DyadicDeltaMode::PhaseSmooth && theta != 0.0 {
                let energy = add(mul(m.key[a], m.key[a]), mul(m.key[b], m.key[b]));
                let extra = mul(mul(0.5, sub(1.0, mul(damping, damping)).max(0.0)), energy);
                m.key_m2[a] = add(m.key_m2[a], extra);
                m.key_m2[b] = add(m.key_m2[b], extra);
            }
            m.key[a] = mul(m.key[a], damping);
            m.key[b] = mul(m.key[b], damping);
        }
        let variance = if mode == DyadicDeltaMode::Off { &[][..] } else { &m.key_m2 };
        self.attend(&m.key, &m.value, m.position, m.mass, variance)
    }
}

fn floor_mass_gate((anchor_max, anchor_mass): (f32, f32), s1: f32, tau_mass: f32) -> f32 {
    let m_ref = anchor_max.max(s1);
    let e_anc = mul(anchor_mass, exp_f32(sub(anchor_max, m_ref)));
    let e_sum = exp_f32(sub(s1, m_ref));
    let w0 = div(e_sum, add(add(e_anc, e_sum), 1e-20));
    div(w0, add(w0, tau_mass))
}

impl DyadicLayerState {
    pub(super) fn sync(&mut self, rows: &Rows<'_>, blocks: usize, reject_nonfinite: bool) -> Result<()> {
        let old = self.sketches.blocks();
        if old > blocks {
            return Err(Error::InvalidArgument("dyadic sealed prefix moved backwards".into()));
        }
        let dim = self.rope.dim;
        let hkv = self.routes.len();
        // Budget for packed readback, compact slices and the temporary raw-bit copy.
        let block_bytes = hkv * dim * (12 * (rows.k.width.words() + rows.v.width.words() + 2) + 24);
        let slab_blocks = (SLAB_BYTES / block_bytes).clamp(1, SLAB_BLOCKS);
        for first in (old..blocks).step_by(slab_blocks) {
            let end = blocks.min(first + slab_blocks);
            let keys = Slab::slices(rows.k, first, end)?;
            let values = Slab::slices(rows.v, first, end)?;
            let [kq, km, kc] = &keys;
            let [vq, vm, vc] = &values;
            crate::eval(&[kq, km, kc, vq, vm, vc])?;
            let keys = Slab::read(&keys)?;
            let values = Slab::read(&values)?;
            for block in first..end {
                let start = Self::block_start(block);
                let rotation: Vec<_> = (0..SEAL_ROWS)
                    .flat_map(|j| self.rope.rotation(-((start + j) as f32)))
                    .collect();
                let mut heads = Vec::with_capacity(hkv);
                let mut words = Vec::with_capacity(hkv * dim.div_ceil(32));
                for head in 0..hkv {
                    let mut k = keys.unpack(rows.k, rows.layer, head, block - first, false)?;
                    let v = values.unpack(rows.v, rows.layer, head, block - first, true)?;
                    let mut m = Moments::empty(dim);
                    for (j, (k, v)) in k.chunks_exact_mut(dim).zip(v.chunks_exact(dim)).enumerate()
                    {
                        let pairs = self.rope.frequencies.len();
                        rotate(k, rotation[j * pairs..(j + 1) * pairs].iter().copied());
                        if reject_nonfinite && k.iter().chain(v).any(|x| !x.is_finite()) {
                            return Err(Error::InvalidArgument(
                                "dyadic sealed rows must be finite".into(),
                            ));
                        }
                        m.push((start + j) as f32, k, v);
                    }
                    words.extend(sketch(&self.rope, &m.key));
                    heads.push(m);
                }
                DyadicSummaryNode::push_block(&mut self.nodes, block, heads);
                self.sketches.append(&words);
            }
        }
        Ok(())
    }

    /// Decode the last position of a committed CPU sealed prefix. Queries are flat
    /// F32 pre-RoPE rows in GQA head order. The result uses that same head order.
    /// The caller supplies a monotonically extended sealed prefix from this layer.
    pub fn try_decode(&mut self, k: &KvPlane, v: &KvPlane, position: u32, queries: &[f32]) -> Result<Vec<f32>> {
        self.try_decode_scaled(k, v, position, queries, rsqrt(self.rope.dim as f32))
    }

    /// Decode with the caller's attention scale, including its square in the variance correction.
    pub fn try_decode_scaled(
        &mut self,
        k: &KvPlane,
        v: &KvPlane,
        position: u32,
        queries: &[f32],
        scale: f32,
    ) -> Result<Vec<f32>> {
        super::check_scale(scale)?;
        let len = position as usize + 1;
        let rows = Rows::new(self, k, v, len, Device::Cpu)?;
        self.rope.check_position(position)?;
        let dim = self.rope.dim;
        let heads = self.routes.len();
        if queries.is_empty() || !queries.len().is_multiple_of(dim * heads) || queries.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidArgument("dyadic attention requires finite F32 GQA queries".into()));
        }
        let blocks = rows.k.sealed_len / SEAL_ROWS;
        self.sync(&rows, blocks, true)?;
        let gqa = queries.len() / (dim * heads);
        let router_mode = self.config.router_mode();
        if router_mode != DyadicRouterMode::SimHash {
            let rgroup_size = resolve_rgroup_size(router_mode, dim, gqa);
            let groups_per_kv = gqa / rgroup_size;
            let mut q_post = queries.to_vec();
            for row in q_post.chunks_exact_mut(dim) {
                self.rope.rotate(row, position as f32);
            }
            let head_scores = if blocks > 0 {
                let subs = self.float_cache.ensure_sub16(rows.k, self.layer, blocks)?;
                score_heads_sub16(&q_post, subs, heads, gqa, blocks, dim, scale)
            } else {
                Vec::new()
            };
            let res_lse = if rgroup_size > 1 && blocks > 0 {
                resident_lse_per_q(rows.k, &q_post, heads, gqa, dim, scale)?
            } else {
                vec![f32::NEG_INFINITY; heads * gqa]
            };
            let mut result = Vec::with_capacity(queries.len());
            for (head, head_queries) in queries.chunks_exact(gqa * dim).enumerate() {
                for gi in 0..groups_per_kv {
                    let s0 = gi * rgroup_size;
                    let q0 = head * gqa + s0;
                    let selected = if blocks == 0 {
                        Vec::new()
                    } else if self.config.top_k >= blocks {
                        (0..blocks).collect()
                    } else {
                        let g_scores = aggregate_group_scores(
                            &head_scores,
                            &res_lse,
                            q0..q0 + rgroup_size,
                            blocks,
                            DyadicScoreNorm::LseMax { add_log_len: false },
                            16,
                        );
                        select_top_k(&g_scores, self.config.top_k)
                    };
                    let sub_q = &head_queries[s0 * dim..(s0 + rgroup_size) * dim];
                    let mut decode = DecodeHead {
                        rope: &self.rope,
                        position,
                        scale,
                        config: self.config,
                        queries: sub_q,
                        acc: sub_q.chunks_exact(dim).map(|_| Softmax::new(dim)).collect(),
                        anchors: Vec::new(),
                        rotated: vec![0.0; dim],
                    };
                    decode.dense(&rows, head, false, 0, len.min(SINK_ROWS))?;
                    decode.dense(&rows, head, true, Self::block_start(blocks), rows.k.tail_len)?;
                    if self.config.delta_mode() == DyadicDeltaMode::PhaseSmooth {
                        decode.anchors.extend(decode.acc.iter().map(|a| (a.max, a.mass)));
                    }
                    let mut remaining = selected.as_slice();
                    for node in &self.nodes {
                        let take = remaining.partition_point(|&b| b < node.start + node.blocks);
                        let (in_node, rest) = remaining.split_at(take);
                        remaining = rest;
                        let mut removed = Moments::empty(dim);
                        for &block in in_node {
                            let (k, v) = rows.block(head, block, &self.rope, true)?;
                            let start = Self::block_start(block);
                            for (j, (k, v)) in k.chunks_exact(dim).zip(v.chunks_exact(dim)).enumerate() {
                                let pos = (start + j) as f32;
                                decode.attend(k, v, pos, 1, &[])?;
                                removed.push(pos, k, v);
                            }
                        }
                        if let Some(residual) = node.heads[head].remainder(&removed) {
                            decode.summary(residual)?;
                        }
                    }
                    for out in decode.acc {
                        result.extend(out.value.into_iter().map(|v| div(v, out.mass)));
                    }
                }
            }
            self.route_gpu = None;
            return Ok(result);
        }
        // The explicit API can continue the same prefix on either substrate.
        if let Some(route) = &self.route_gpu {
            for (state, src) in self.routes.iter_mut().zip(route.to_bits()?.chunks_exact(route.shape()[1])) {
                *state = LruRouteState::read(&src[..route_ops::HEADER]);
            }
        }
        let mut routes = Vec::with_capacity(heads);
        let mut result = Vec::with_capacity(queries.len());
        for (head, queries) in queries.chunks_exact(queries.len() / heads).enumerate() {
            let signs: Vec<_> = queries.chunks_exact(dim).map(|q| sketch(&self.rope, q)).collect();
            let selected = self.routes[head].select(&self.sketches, head, &signs, dim, self.config.top_k);
            let mut decode = DecodeHead {
                rope: &self.rope,
                position,
                scale,
                config: self.config,
                queries,
                acc: queries.chunks_exact(dim).map(|_| Softmax::new(dim)).collect(),
                anchors: Vec::new(),
                rotated: vec![0.0; dim],
            };
            decode.dense(&rows, head, false, 0, len.min(SINK_ROWS))?;
            decode.dense(&rows, head, true, Self::block_start(blocks), rows.k.tail_len)?;
            if self.config.delta_mode() == DyadicDeltaMode::PhaseSmooth {
                decode.anchors.extend(decode.acc.iter().map(|a| (a.max, a.mass)));
            }
            let mut remaining = selected.as_slice();
            for node in &self.nodes {
                let take = remaining.partition_point(|&b| b < node.start + node.blocks);
                let (in_node, rest) = remaining.split_at(take);
                remaining = rest;
                let mut removed = Moments::empty(dim);
                for &block in in_node {
                    let (k, v) = rows.block(head, block, &self.rope, true)?;
                    let start = Self::block_start(block);
                    for (j, (k, v)) in k.chunks_exact(dim).zip(v.chunks_exact(dim)).enumerate() {
                        let pos = (start + j) as f32;
                        decode.attend(k, v, pos, 1, &[])?;
                        removed.push(pos, k, v);
                    }
                }
                if let Some(residual) = node.heads[head].remainder(&removed) {
                    decode.summary(residual)?;
                }
            }
            for out in decode.acc {
                result.extend(out.value.into_iter().map(|v| div(v, out.mass)));
            }
            routes.push(selected);
        }
        for (route, selected) in self.routes.iter_mut().zip(routes) {
            route.record(&selected, blocks);
        }
        self.route_gpu = None;
        Ok(result)
    }
}
