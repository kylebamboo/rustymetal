//! `qwen3vl_merger` encoder (docs/VISION.md §4.1): two temporal patch kernels summed, learned
//! positions resized bilinearly (aligned corners), 2-axis vision RoPE, pre-LN ViT blocks with a
//! fused QKV, `post_ln`, then the 2x2 merger MLP. Patches run in 2x2-block order throughout.

use super::weights::{LinearShape, ProjectorWeights, TensorShape};
use super::VisionConfig;
use crate::nn::activations::{GeluVariant, apply_gelu_variant, bidirectional_attention_unbiased};
use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

struct Layer<T = Array, L = Linear> {
    ln1: (T, T),
    qkv: L,
    o: L,
    ln2: (T, T),
    up: L,
    down: L,
}

pub(super) struct QwenVit<T = Array, L = Linear> {
    /// `[n_embd, 3 * p * p]` F32, features ordered (channel, row, column)
    patch0: T,
    /// Optional second temporal patch kernel (`v.patch_embd.weight.1`); absent for 1-kernel Conv2d (`SigLIP2` / `Qwen3.5`).
    patch1: Option<T>,
    patch_bias: T,
    /// host copy of the learned `[side * side, n_embd]` position table
    pos_table: Vec<f32>,
    pos_side: usize,
    gelu: GeluVariant,
    layers: Vec<Layer<T, L>>,
    post_ln: (T, T),
    mm0: L,
    mm2: L,
}

const ROPE_THETA: f64 = 10_000.0;

impl<T: TensorShape, L: LinearShape> QwenVit<T, L> {
    pub(super) fn load(g: &impl ProjectorWeights<Tensor = T, Linear = L>, c: &VisionConfig) -> Result<Self> {
        let p = c.patch_size;
        let patch_w = |name: &str| -> Result<T> {
            let w = g.tensor_f32(name)?;
            if w.shape() != [c.n_embd, 3, p, p] {
                return Err(Error::Format(format!("mmproj: {name} has shape {:?}, expected [{}, 3, {p}, {p}]", w.shape(), c.n_embd)));
            }
            w.reshape(&[c.n_embd, 3 * p * p])
        };
        let deepstack = g.header().get("clip.vision.is_deepstack_layers").and_then(|v| v.as_array()).and_then(|a| a.as_bools()).is_some_and(|b| b.iter().any(|&x| x));
        if deepstack {
            return Err(Error::Unsupported("qwen3vl_merger deepstack layers are not supported".into()));
        }
        let use_silu = g.header().get("clip.use_silu").and_then(|v| v.as_bool()) == Some(true);
        if use_silu {
            return Err(Error::Unsupported(
                "mmproj: clip.use_silu=true is not supported for qwen3vl_merger".into(),
            ));
        }
        let use_gelu = g.header().get("clip.use_gelu").and_then(|v| v.as_bool());
        let use_gelu_erf = g.header().get("clip.use_gelu_erf").and_then(|v| v.as_bool()) == Some(true);
        let gelu = if use_gelu_erf {
            GeluVariant::Erf
        } else if use_gelu == Some(false) {
            return Err(Error::Unsupported(
                "mmproj: QuickGELU (clip.use_gelu=false) is not supported".into(),
            ));
        } else {
            GeluVariant::Tanh
        };
        if c.size.align != 2 * p {
            return Err(Error::Format("mmproj: qwen3vl_merger merges 2x2 patches".into()));
        }
        let patch0 = patch_w("v.patch_embd.weight")?;
        let patch1 = if g.has("v.patch_embd.weight.1") {
            Some(patch_w("v.patch_embd.weight.1")?)
        } else {
            None
        };
        let patch_bias = g.tensor_f32("v.patch_embd.bias")?;
        let pos = g.tensor_f32("v.position_embd.weight")?;
        let n_pos = pos.shape().first().copied().unwrap_or(0);
        let side = (n_pos as f64).sqrt() as usize;
        if side * side != n_pos || side < 2 || pos.shape() != [n_pos, c.n_embd] {
            return Err(Error::Format(format!("mmproj: position table {:?} is not a square grid of {} features", pos.shape(), c.n_embd)));
        }
        let pos_table = pos.host_values()?;
        let ln = |n: &str| -> Result<(T, T)> { Ok((g.tensor_f32(&format!("{n}.weight"))?, g.tensor_f32(&format!("{n}.bias"))?)) };
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("v.blk.{i}");
            let layer = Layer {
                ln1: ln(&format!("{b}.ln1"))?,
                qkv: g.linear(&format!("{b}.attn_qkv"), true)?,
                o: g.linear(&format!("{b}.attn_out"), true)?,
                ln2: ln(&format!("{b}.ln2"))?,
                up: g.linear(&format!("{b}.ffn_up"), true)?,
                down: g.linear(&format!("{b}.ffn_down"), true)?,
            };
            if layer.qkv.out_features() != 3 * c.n_embd || layer.up.out_features() != c.n_ff {
                return Err(Error::Format(format!("mmproj: layer {i} projections do not match n_embd / n_ff")));
            }
            layers.push(layer);
        }
        let mm0 = g.linear("mm.0", true)?;
        let mm2 = g.linear("mm.2", true)?;
        if mm0.in_features() != 4 * c.n_embd
            || mm0.out_features() != mm2.in_features()
            || mm2.out_features() != c.projection_dim
        {
            return Err(Error::Format("mmproj: merger shapes do not match n_embd / projection_dim".into()));
        }
        Ok(QwenVit { patch0, patch1, patch_bias, pos_table, pos_side: side, gelu, layers, post_ln: ln("v.post_ln")?, mm0, mm2 })
    }

}

impl QwenVit {
    /// `planar`: normalised `[3, h, w]` f32. Returns F32 `[(w/32) * (h/32), projection_dim]`.
    pub(super) fn forward(&self, c: &VisionConfig, planar: &[f32], w: usize, h: usize, dev: Device, exec: ExecMode) -> Result<Array> {
        let p = c.patch_size;
        let (gw, gh) = (w / p, h / p);
        if gw % 2 != 0 || gh % 2 != 0 || planar.len() != 3 * w * h {
            return Err(Error::InvalidArgument(format!("qwen3vl encoder needs a {}-aligned image, got {w}x{h}", 2 * p)));
        }
        let n = gw * gh;
        let order = block_order(gw, gh);
        let mm = match exec {
            ExecMode::Fast => MatmulImpl::Fast,
            _ => MatmulImpl::Exact,
        };

        // patch rows in block order: features (channel, ky, kx)
        let k = 3 * p * p;
        let mut rows = vec![0f32; n * k];
        for (seq, &(py, px)) in order.iter().enumerate() {
            let dst = &mut rows[seq * k..(seq + 1) * k];
            for ch in 0..3 {
                for ky in 0..p {
                    let src = ch * w * h + (py * p + ky) * w + px * p;
                    dst[ch * p * p + ky * p..ch * p * p + ky * p + p].copy_from_slice(&planar[src..src + p]);
                }
            }
        }
        let xp = Array::from_slice(&rows, &[n, k], dev)?;
        let conv = |wt: &Array| mm.matmul(&xp, &wt.try_t()?);
        let mut x = match &self.patch1 {
            Some(p1) => conv(&self.patch0)?.try_binary(&conv(p1)?, BinaryOp::Add)?,
            None => conv(&self.patch0)?,
        };
        x = x.try_binary(&self.patch_bias, BinaryOp::Add)?;
        let pos = interp_pos(&self.pos_table, self.pos_side, c.n_embd, gw, gh);
        let mut pos_blocks = vec![0f32; n * c.n_embd];
        for (seq, &(py, px)) in order.iter().enumerate() {
            let src = (py * gw + px) * c.n_embd;
            pos_blocks[seq * c.n_embd..(seq + 1) * c.n_embd].copy_from_slice(&pos[src..src + c.n_embd]);
        }
        x = x.try_binary(&Array::from_slice(&pos_blocks, &[n, c.n_embd], dev)?, BinaryOp::Add)?;

        // vision RoPE: pairs (j, j + d/2); j < d/4 by row, the rest by column
        let d = c.head_dim();
        let half = d / 2;
        let quarter = half / 2;
        let inv = reference::rope::default_inv_freq(half, ROPE_THETA);
        if inv.len() != quarter {
            return Err(Error::Internal("vision rope frequency count".into()));
        }
        let inv2: Vec<f64> = inv.iter().chain(inv.iter()).copied().collect();
        let mut posv = Vec::with_capacity(n * half);
        for &(py, px) in &order {
            posv.extend(std::iter::repeat_n(py as u32, quarter));
            posv.extend(std::iter::repeat_n(px as u32, half - quarter));
        }
        let (cos, sin) = crate::rope::position_tables(&posv, &inv2, dev)?;
        let scale = 1.0 / (d as f32).sqrt();

        for l in &self.layers {
            let hn = x.try_layer_norm(&l.ln1.0, &l.ln1.1, c.eps)?;
            let qkv = l.qkv.forward_with(&hn, mm)?;
            let part = |i: usize| -> Result<Array> {
                qkv.try_slice(-1, i * c.n_embd, (i + 1) * c.n_embd)?.try_reshape(&[1, n, c.n_head, d])?.try_transpose(&[0, 2, 1, 3])
            };
            let q = part(0)?.try_rope(&cos, &sin, false)?;
            let kk = part(1)?.try_rope(&cos, &sin, false)?;
            let v = part(2)?;
            let a = bidirectional_attention_unbiased(&q, &kk, &v, scale, AttnMask::None, exec)?;
            let a = a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[n, c.n_embd])?;
            x = x.try_binary(&l.o.forward_with(&a, mm)?, BinaryOp::Add)?;
            let hn = x.try_layer_norm(&l.ln2.0, &l.ln2.1, c.eps)?;
            let up = l.up.forward_with(&hn, mm)?;
            let act = apply_gelu_variant(&up, self.gelu)?;
            x = x.try_binary(&l.down.forward_with(&act, mm)?, BinaryOp::Add)?;
        }
        let x = x.try_layer_norm(&self.post_ln.0, &self.post_ln.1, c.eps)?;
        let merged = x.try_reshape(&[n / 4, 4 * c.n_embd])?;
        let y = self.mm0.forward_with(&merged, mm)?;
        let y = apply_gelu_variant(&y, self.gelu)?;
        let y = self.mm2.forward_with(&y, mm)?;
        if y.dtype() != Dtype::F32 { y.try_astype(Dtype::F32) } else { Ok(y) }
    }
}

/// Patch `(row, col)` of each sequence position: merged rows, merged columns, then the 2x2 block.
pub(super) fn block_order(gw: usize, gh: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(gw * gh);
    for ty in 0..gh / 2 {
        for tx in 0..gw / 2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    v.push((2 * ty + dy, 2 * tx + dx));
                }
            }
        }
    }
    v
}

/// The `[side, side]` position table resized to `[gh, gw]` (raster order) by bilinear
/// interpolation with aligned corners, in f32 as the reference computes it.
fn interp_pos(table: &[f32], side: usize, e: usize, gw: usize, gh: usize) -> Vec<f32> {
    if gw == side && gh == side {
        return table.to_vec();
    }
    let sf = |out: usize| -> f32 { if out > 1 { (out - 1) as f32 / (side - 1) as f32 } else { out as f32 / side as f32 } };
    let (sf0, sf1) = (sf(gw), sf(gh));
    let coord = |i: usize, s: f32| -> (usize, usize, f32) {
        let x = i as f32 / s;
        let x0 = x.floor() as i64;
        let (a, b) = (x0.clamp(0, side as i64 - 1) as usize, (x0 + 1).clamp(0, side as i64 - 1) as usize);
        (a, b, (x - a as f32).clamp(0.0, 1.0))
    };
    let mut out = vec![0f32; gw * gh * e];
    for i1 in 0..gh {
        let (y0, y1, dy) = coord(i1, sf1);
        for i0 in 0..gw {
            let (x0, x1, dx) = coord(i0, sf0);
            let o = (i1 * gw + i0) * e;
            let (ra, rb, rc, rd) = ((y0 * side + x0) * e, (y0 * side + x1) * e, (y1 * side + x0) * e, (y1 * side + x1) * e);
            for f in 0..e {
                let (a, b, cc, dd) = (table[ra + f], table[rb + f], table[rc + f], table[rd + f]);
                out[o + f] = a * (1.0 - dx) * (1.0 - dy) + b * dx * (1.0 - dy) + cc * (1.0 - dx) * dy + dd * dx * dy;
            }
        }
    }
    out
}
