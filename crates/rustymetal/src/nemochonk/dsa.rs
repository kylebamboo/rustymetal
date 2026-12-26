//! Strict FP32 DSA Lightning Indexer (`kpool = 1`, `LayerNorm 1e-6`, `Tq <= 64` tiling when
//! `Tk > 4096`, silent full causal fallback when `n_kv <= top_k`) and `16Q/1KV D=256` NoPE MQA
//! (`docs/FP_CONTRACT_NEMOCHONK.md` §5).

use super::lin_forward;
use crate::bert::LayerNorm;
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::{Linear, Projections};
use crate::qwen4::{
    QsaSelection, append_kv_4d, sparse_gqa_attention_cached_with, try_qsa_select,
};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};

/// Maximum key count representable as exact consecutive `f32` integers (`2^24`).
const MAX_EXACT_F32_POOLS: usize = 1 << 24;

/// Maximum query rows per `QsaSelect` tile when `t_k > DSA_TILE_TK_THRESHOLD` (bounds bitonic
/// sort scratch memory).
pub const DSA_SELECT_Q_TILE: usize = 64;
/// Key-length threshold above which `QsaSelect` tiles query rows at `<= DSA_SELECT_Q_TILE`.
pub const DSA_TILE_TK_THRESHOLD: usize = 4096;

/// Strict FP32 4/8-head DSA Lightning Indexer (`kpool = 1`, `qwen4_idx_pool = None`).
pub struct NemoChonkDsaIndexer {
    pub q_input_norm: LayerNorm,
    pub k_norm: LayerNorm,
    pub wq_b: Linear,
    pub wk: Linear,
    pub weights_proj: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
    pub top_k: usize,
}

/// NoPE Sparse-MQA + FP32 DSA attention mixer.
pub struct NemoChonkMqaLayer {
    pub qkv: Projections,
    pub wo: Linear,
    pub indexer: NemoChonkDsaIndexer,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

fn append_idx_k_3d(buf: Option<&Array>, new_rows: &Array, offset: usize, target: usize) -> Result<Array> {
    let &[b_sz, t, d] = new_rows.shape() else {
        return Err(Error::Internal("nemochonk dsa: idx_k must be 3-D".into()));
    };
    let need = offset + t;
    match buf {
        Some(b) if b.shape()[1] >= target && (b.shape()[1] == target || !b.is_shared_storage()) => {
            Array::try_write_slice(b, new_rows, 1, offset)
        }
        _ => {
            let dev = new_rows.device();
            let zero = Array::scalar(0.0, dev)?;
            let old = buf.map_or(0, |b| offset.min(b.shape()[1]));
            let mut parts = Vec::new();
            if let Some(b) = buf.filter(|_| old > 0) {
                parts.push(b.try_slice(1, 0, old)?);
            }
            parts.push(new_rows.clone());
            if target > need {
                parts.push(zero.try_broadcast_to(&[b_sz, target - need, d])?);
            }
            let refs: Vec<&Array> = parts.iter().collect();
            Array::try_concatenate(&refs, 1)
        }
    }
}

/// Multiply unrounded `F32` `x32` by `lin` without narrowing `x32` to BF16/F16.
fn linear_f32_unrounded(lin: &Linear, x32: &Array, mm: crate::MatmulImpl) -> Result<Array> {
    match lin {
        Linear::Dense { w, bias } if w.dtype() != Dtype::F32 => {
            let w32 = w.try_astype(Dtype::F32)?;
            let y = mm.matmul(x32, &w32.try_t()?)?;
            match bias {
                Some(b) => y.try_binary(&b.try_astype(Dtype::F32)?, BinaryOp::Add),
                None => Ok(y),
            }
        }
        _ => lin_forward(lin, x32, mm)?.try_astype(Dtype::F32),
    }
}

impl NemoChonkDsaIndexer {
    /// Update cached FP32 `idx_k` (`kpool = 1`, `qwen4_idx_pool = None`) and compute sparse key
    /// selection [`QsaSelection`]. When `t_k <= self.top_k`, returns `AllCausal` silently without
    /// running `wq_b`, `weights_proj`, or top-k selection.
    pub fn select_keys(
        &self,
        x: &Array,
        prev_k: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        mm: crate::MatmulImpl,
    ) -> Result<(QsaSelection, Option<Array>)> {
        let &[b, t_q, _] = x.shape() else {
            return Err(Error::InvalidArgument(format!(
                "nemochonk dsa expects [B, T, D], got {:?}",
                x.shape()
            )));
        };
        if b == 0 || t_q == 0 {
            return Err(Error::InvalidArgument("nemochonk dsa requires positive B and T".into()));
        }
        let t_k = offset
            .checked_add(t_q)
            .ok_or_else(|| Error::Unsupported("QSA key length overflow".into()))?;
        if t_k > MAX_EXACT_F32_POOLS {
            return Err(Error::Unsupported("QSA pool count exceeds 2^24 exact f32 index limit".into()));
        }
        u32::try_from(t_k).map_err(|_| Error::Unsupported("QSA key length beyond 2^32-1".into()))?;

        // 1. Key path (always updated so subsequent steps have complete FP32 key history).
        let k_raw = lin_forward(&self.wk, x, mm)?.try_astype(Dtype::F32)?;
        let k_new = k_raw.try_layer_norm(&self.k_norm.weight, &self.k_norm.bias, self.k_norm.eps)?;
        let (k_store, next_k) = match cache_cfg {
            Some(cfg) => {
                let buf = append_idx_k_3d(prev_k, &k_new, offset, cfg.rows_at(t_k))?;
                (buf.clone(), Some(buf))
            }
            None => (k_new, None),
        };

        // Silent non-error fallback when n_kv <= top_k (2048): skip top-k selection, full causal mask.
        if t_k <= self.top_k {
            return Ok((QsaSelection::AllCausal, next_k));
        }

        // 2. Strict FP32 query + head weights (never narrow `q_in` or `x32` to BF16/F16).
        let dev = x.device();
        let x32 = x.try_astype(Dtype::F32)?;
        let q_in = x32.try_layer_norm(&self.q_input_norm.weight, &self.q_input_norm.bias, self.q_input_norm.eps)?;
        let q = linear_f32_unrounded(&self.wq_b, &q_in, mm)?
            .try_reshape(&[b, t_q, self.num_heads, self.head_dim])?
            .try_transpose(&[0, 2, 1, 3])?; // [B, H_idx, T_q, D_idx]

        let w_scale = reference::ops::rsqrt((self.head_dim * self.num_heads) as f32);
        let w = linear_f32_unrounded(&self.weights_proj, &x32, mm)?
            .try_binary(&Array::scalar(w_scale, dev)?, BinaryOp::Mul)?
            .try_transpose(&[0, 2, 1])?
            .try_reshape(&[b, self.num_heads, t_q, 1])?; // [B, H_idx, T_q, 1]

        let k_vis = if k_store.shape()[1] == t_k {
            k_store
        } else {
            k_store.try_slice(1, 0, t_k)?
        };

        let tile_q = if t_k > DSA_TILE_TK_THRESHOLD && t_q > DSA_SELECT_Q_TILE {
            DSA_SELECT_Q_TILE
        } else {
            t_q
        };
        let max_keys = self.top_k.min(t_k);
        let row_counts: Vec<usize> = (0..t_q).map(|i| (offset + i + 1).min(max_keys)).collect();

        if tile_q == t_q {
            let s_vis = self.score_tile(&q, &w, &k_vis, b, t_q, t_k, mm)?;
            let (key_idx, counts) = try_qsa_select(&s_vis, offset, t_k, 1, self.top_k, max_keys)?;
            return Ok((QsaSelection::Gathered { key_idx, counts, row_counts, max_keys }, next_k));
        }

        // Tile query rows at <= 64 when Tk > 4096 to keep bitonic sort scratch bounded.
        let mut idx_tiles = Vec::with_capacity(t_q.div_ceil(tile_q));
        let mut cnt_tiles = Vec::with_capacity(t_q.div_ceil(tile_q));
        let mut start = 0usize;
        while start < t_q {
            let end = (start + tile_q).min(t_q);
            let sub = end - start;
            let qs = q.try_slice(2, start, end)?;
            let ws = w.try_slice(2, start, end)?;
            let s_sub = self.score_tile(&qs, &ws, &k_vis, b, sub, t_k, mm)?;
            let (ki, ci) = try_qsa_select(&s_sub, offset + start, t_k, 1, self.top_k, max_keys)?;
            idx_tiles.push(ki);
            cnt_tiles.push(ci);
            start = end;
        }
        let ki_refs: Vec<&Array> = idx_tiles.iter().collect();
        let ci_refs: Vec<&Array> = cnt_tiles.iter().collect();
        let key_idx = Array::try_concatenate(&ki_refs, 1)?;
        let counts = Array::try_concatenate(&ci_refs, 1)?;
        Ok((QsaSelection::Gathered { key_idx, counts, row_counts, max_keys }, next_k))
    }

    /// Strict FP32 score tile: `sum_{h=0..H_idx-1} mul(w_h, relu(q_h @ k^T))` (left fold).
    /// On decode (`sub_q == 1`) under `MatmulImpl::Fast`, dispatches `[B, H_idx, D_idx] @ [B, D_idx, T_k]`
    /// via `mm.matmul` (`FastMatmul`) so `t1_dense_mv_kc_{m4,m8}_f32` runs 100% in FP32 with a single
    /// zero-copy `k_vis` transpose (never casting `q_idx` or `k_idx` to F16/BF16).
    #[allow(clippy::too_many_arguments)]
    fn score_tile(
        &self,
        q: &Array,
        w: &Array,
        k_vis: &Array,
        b: usize,
        sub_q: usize,
        t_k: usize,
        mm: crate::MatmulImpl,
    ) -> Result<Array> {
        let qk = if sub_q == 1 && mm == crate::MatmulImpl::Fast {
            let q_3d = q.try_reshape(&[b, self.num_heads, self.head_dim])?;
            let k_t_3d = k_vis.try_transpose(&[0, 2, 1])?;
            mm.matmul(&q_3d, &k_t_3d)?
                .try_reshape(&[b, self.num_heads, 1, t_k])?
        } else {
            let k_t = k_vis
                .try_reshape(&[b, 1, t_k, self.head_dim])?
                .try_transpose(&[0, 1, 3, 2])?;
            q.try_matmul(&k_t)? // [B, H_idx, sub_q, T_k] F32
        };
        let hs = qk.try_relu()?.try_binary(w, BinaryOp::Mul)?;
        let mut s_vis = hs.try_slice(1, 0, 1)?.try_reshape(&[b, sub_q, t_k])?;
        for h in 1..self.num_heads {
            let sh = hs.try_slice(1, h, h + 1)?.try_reshape(&[b, sub_q, t_k])?;
            s_vis = s_vis.try_binary(&sh, BinaryOp::Add)?;
        }
        Ok(s_vis)
    }

    pub fn arrays(&self, out: &mut Vec<Array>) {
        out.push(self.q_input_norm.weight.clone());
        out.push(self.q_input_norm.bias.clone());
        out.push(self.k_norm.weight.clone());
        out.push(self.k_norm.bias.clone());
        for l in [&self.wq_b, &self.wk, &self.weights_proj] {
            crate::mtp::lin_arrays(l, out);
        }
    }
}

impl NemoChonkMqaLayer {
    /// Forward pass returning `(out [B, T, D], new_kv, new_idx_k)`.
    #[allow(clippy::type_complexity)]
    pub fn forward(
        &self,
        x: &Array,
        layer_idx: usize,
        cache: Option<&KvCache>,
        offset: usize,
        mm: crate::MatmulImpl,
        fast: bool,
    ) -> Result<(Array, Option<(Array, Array)>, Option<Array>)> {
        let prev_kv = cache.and_then(|c| c.stores(layer_idx));
        let prev_idx_k = cache.and_then(|c| c.qwen4_idx_k.get(layer_idx).and_then(Option::as_ref));
        let cache_cfg = cache.map(KvCache::config);
        self.forward_with_kv(x, prev_kv, prev_idx_k, cache_cfg, offset, mm, fast)
    }

    /// Forward pass against explicit optional KV and FP32 DSA indexer stores (shared by trunk
    /// blocks and inline MTP `blk.{layers}`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn forward_with_kv(
        &self,
        x: &Array,
        prev_kv: Option<(&Array, &Array)>,
        prev_idx_k: Option<&Array>,
        cache_cfg: Option<&KvCacheConfig>,
        offset: usize,
        mm: crate::MatmulImpl,
        fast: bool,
    ) -> Result<(Array, Option<(Array, Array)>, Option<Array>)> {
        let &[b, t_q, _] = x.shape() else {
            return Err(Error::InvalidArgument(format!(
                "nemochonk mqa expects [B, T, D], got {:?}",
                x.shape()
            )));
        };
        let dt = x.dtype();
        let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
        let scale = reference::ops::rsqrt(self.head_dim as f32);

        let qkv = self.qkv.forward_with(x, mm)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal("nemochonk mqa qkv yields three outputs".into()));
        };
        let q = yq.try_astype(dt)?.try_reshape(&[b, t_q, self.num_heads, self.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
        let k = yk.try_astype(dt)?.try_reshape(&[b, t_q, self.num_kv_heads, self.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
        let v = yv.try_astype(dt)?.try_reshape(&[b, t_q, self.num_kv_heads, self.head_dim])?.try_transpose(&[0, 2, 1, 3])?;

        let (sel, next_idx_k) = self.indexer.select_keys(x, prev_idx_k, cache_cfg, offset, mm)?;

        let (attn_out, new_kv) = match cache_cfg {
            None => {
                let o = match sel {
                    QsaSelection::AllCausal => {
                        AttnImpl::Exact.attend(&q, &k, &v, scale, AttnMask::Causal { offset: off32, window: 0 })?
                    }
                    QsaSelection::Gathered { .. } => {
                        sparse_gqa_attention_cached_with(&q, &k, &v, t_q, scale, &sel, off32, false)?
                    }
                };
                (o, None)
            }
            Some(cfg) => {
                let t_k = offset + t_q;
                let store_dt = cfg.store_dt(k.dtype());
                let ks_new = k.try_astype(store_dt)?;
                let vs_new = v.try_astype(store_dt)?;
                let target = cfg.rows_at(t_k);
                let (prev_k, prev_v) = prev_kv.map_or((None, None), |(pk, pv)| (Some(pk), Some(pv)));
                let k_store = append_kv_4d(prev_k, &ks_new, offset, target)?;
                let v_store = append_kv_4d(prev_v, &vs_new, offset, target)?;
                let o = sparse_gqa_attention_cached_with(&q, &k_store, &v_store, t_k, scale, &sel, off32, fast)?;
                (o, Some((k_store, v_store)))
            }
        };

        let merged = attn_out
            .try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[b, t_q, self.num_heads * self.head_dim])?;
        let out = lin_forward(&self.wo, &merged, mm)?.try_astype(dt)?;
        Ok((out, new_kv, next_idx_k))
    }

    pub fn arrays(&self, out: &mut Vec<Array>) {
        match &self.qkv {
            Projections::Fused { layer, .. } => crate::mtp::lin_arrays(layer, out),
            Projections::Grouped { groups, .. } => {
                for (l, _) in groups {
                    crate::mtp::lin_arrays(l, out);
                }
            }
            Projections::Separate(parts) => {
                for l in parts {
                    crate::mtp::lin_arrays(l, out);
                }
            }
        }
        crate::mtp::lin_arrays(&self.wo, out);
        self.indexer.arrays(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, MatmulImpl};

    #[test]
    fn dsa_select_tiled_tq_gt_64_matches_untiled_0ulp() -> Result<()> {
        let (d, h_idx, d_idx, top_k) = (4usize, 4usize, 4usize, 8usize);
        let offset = 4030usize;
        let t_q = 70usize;
        let t_k = offset + t_q;
        let prev_vals: Vec<f32> = (0..offset * d_idx).map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.04).collect();
        let x_vals: Vec<f32> = (0..t_q * d).map(|i| (((i * 29 + 5) % 31) as f32 - 15.0) * 0.05).collect();

        let mut cpu_bits = None;
        let mut gpu_bits = None;
        for dev in [Device::Cpu, Device::Gpu] {
            let q_ln = LayerNorm {
                weight: Array::from_slice(&vec![1.0f32; d], &[d], dev)?,
                bias: Array::from_slice(&vec![0.0f32; d], &[d], dev)?,
                eps: 1e-6,
            };
            let k_ln = LayerNorm {
                weight: Array::from_slice(&vec![1.0f32; d_idx], &[d_idx], dev)?,
                bias: Array::from_slice(&vec![0.0f32; d_idx], &[d_idx], dev)?,
                eps: 1e-6,
            };
            let mk = |rows: usize, cols: usize, scale: f32| -> Result<Linear> {
                let vals: Vec<f32> = (0..rows * cols).map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * scale).collect();
                Ok(Linear::Dense { w: Array::from_slice(&vals, &[rows, cols], dev)?, bias: None })
            };
            let idx = NemoChonkDsaIndexer {
                num_heads: h_idx,
                head_dim: d_idx,
                top_k,
                q_input_norm: q_ln,
                wq_b: mk(h_idx * d_idx, d, 0.05)?,
                wk: mk(d_idx, d, 0.05)?,
                k_norm: k_ln,
                weights_proj: mk(h_idx, d, 0.05)?,
            };

            // Pre-populated k_store with offset = 4030, plus t_q = 70 (> DSA_SELECT_Q_TILE = 64)
            // -> t_k = 4100 (> DSA_TILE_TK_THRESHOLD = 4096), triggering the tiled selection loop
            // with H_idx = 4 (> 1) so the multi-head left-fold runs on both CPU and GPU.
            let prev_k = Array::from_slice(&prev_vals, &[1, offset, d_idx], dev)?;
            let x = Array::from_slice(&x_vals, &[1, t_q, d], dev)?;
            let cfg = KvCacheConfig::default();

            let (sel, next_k) = idx.select_keys(&x, Some(&prev_k), Some(&cfg), offset, MatmulImpl::Exact)?;
            let (tiled_idx, tiled_cnt) = match sel {
                QsaSelection::Gathered { key_idx, counts, .. } => (key_idx, counts),
                QsaSelection::AllCausal => return Err(Error::Internal("expected Gathered selection".into())),
            };
            let k_store = next_k.ok_or_else(|| Error::Internal("missing next_k".into()))?;
            let x32 = x.try_astype(Dtype::F32)?;
            let q_in = x32.try_layer_norm(&idx.q_input_norm.weight, &idx.q_input_norm.bias, idx.q_input_norm.eps)?;
            let q = linear_f32_unrounded(&idx.wq_b, &q_in, MatmulImpl::Exact)?
                .try_reshape(&[1, t_q, h_idx, d_idx])?
                .try_transpose(&[0, 2, 1, 3])?;
            let w_scale = reference::ops::rsqrt((d_idx * h_idx) as f32);
            let w = linear_f32_unrounded(&idx.weights_proj, &x32, MatmulImpl::Exact)?
                .try_binary(&Array::scalar(w_scale, dev)?, BinaryOp::Mul)?
                .try_transpose(&[0, 2, 1])?
                .try_reshape(&[1, h_idx, t_q, 1])?;
            let k_vis = k_store.try_slice(1, 0, t_k)?;
            let s_full = idx.score_tile(&q, &w, &k_vis, 1, t_q, t_k, MatmulImpl::Exact)?;
            let (ref_idx, ref_cnt) = try_qsa_select(&s_full, offset, t_k, 1, top_k, top_k)?;
            let ti = tiled_idx.to_bits()?;
            let tc = tiled_cnt.to_bits()?;
            assert_eq!(ti, ref_idx.to_bits()?, "tiled vs untiled key_idx mismatch on {dev:?}");
            assert_eq!(tc, ref_cnt.to_bits()?, "tiled vs untiled counts mismatch on {dev:?}");
            if dev == Device::Cpu {
                cpu_bits = Some((ti, tc));
            } else {
                gpu_bits = Some((ti, tc));
            }
        }
        assert_eq!(gpu_bits, cpu_bits, "tiled H_idx=4 QsaSelect GPU vs CPU must be 0-ULP identical");
        Ok(())
    }

    #[test]
    fn dsa_decode_fast_selects_t1_dense_mv_kc_m4_and_m8_f32() -> Result<()> {
        for (h_idx, want) in [(4usize, "m4"), (8usize, "m8")] {
            let (b, d_idx, cap, t_k) = (2usize, 128usize, 4096usize, 2049usize);
            let q = Array::from_slice(&vec![0.1f32; b * h_idx * d_idx], &[b, 1, h_idx, d_idx], Device::Cpu)?
                .try_transpose(&[0, 2, 1, 3])?
                .try_reshape(&[b, h_idx, d_idx])?;
            let k_store = Array::from_slice(&vec![0.2f32; b * cap * d_idx], &[b, cap, d_idx], Device::Cpu)?;
            let k_t_3d = k_store.try_slice(1, 0, t_k)?.try_transpose(&[0, 2, 1])?;
            let p = crate::eval::matmul_params(&q, &k_t_3d)?;
            assert_eq!(p.b_rs, 1, "k_t_3d must be K-contiguous (zero-copy transpose)");
            assert_eq!(
                crate::eval::fast_matmul::decode_matvec_mr(&p, Dtype::F32, Dtype::F32),
                Some(want),
                "H_idx={h_idx} decode DSA must dispatch t1_dense_mv_kc_{want}_f32"
            );
        }
        Ok(())
    }
}
