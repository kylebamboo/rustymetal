//! Llama 4 tiled vision tower and projector (docs/FP_CONTRACT_LLAMA4.md §3).

use super::weights::{LinearShape, ProjectorWeights, TensorShape};
use super::{ImageEmbedding, VisionConfig, md_opt_usize, preprocess};
use crate::gguf::Header;
use crate::image::{MAX_PIXELS, RgbImage};
use crate::mmproj::MAX_MEDIA_TOKENS;
use crate::nn::Linear;
use crate::nn::activations::{GeluVariant, apply_gelu_variant, bidirectional_attention_unbiased};
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

pub(super) const SEPARATORS: [&str; 3] = ["<|tile_x_separator|>", "<|tile_y_separator|>", "<|image|>"];

pub(super) fn sizing(g: &Header, patch: usize, head_dim: usize, mean: [f32; 3], std: [f32; 3]) -> Result<(usize, preprocess::SizeRule)> {
    let sz = md_opt_usize(g, "clip.vision.image_size")?.unwrap_or(336);
    let m = md_opt_usize(g, "clip.vision.projector.scale_factor")?.unwrap_or(2);
    let t = md_opt_usize(g, "clip.vision.image_max_tiles")?.unwrap_or(16);
    if !(1..=2048).contains(&sz) || !sz.is_multiple_of(patch) {
        return Err(Error::Format(format!("mmproj: llama4 image_size {sz} out of range 1..=2048 or not divisible by patch_size {patch}")));
    }
    let grid = sz / patch;
    if !(1..=16).contains(&m) || !grid.is_multiple_of(m) {
        return Err(Error::Format(format!("mmproj: llama4 grid_side {grid} is not divisible by pixel_shuffle scale {m}")));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Format(format!("mmproj: llama4 head_dim {head_dim} must be a positive multiple of 4 for 2D RoPE")));
    }
    if !(1..=16).contains(&t) {
        return Err(Error::Format(format!("mmproj: llama4 max_tiles {t} out of range 1..=16")));
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(Error::Format("mmproj: clip.vision.image_mean/image_std must be finite with std > 0".into()));
    }
    if g.get("clip.use_silu").and_then(|v| v.as_bool()) == Some(true) {
        return Err(Error::Unsupported("mmproj: clip.use_silu=true is not supported for llama4".into()));
    }
    if g.get("clip.use_gelu").and_then(|v| v.as_bool()) == Some(false)
        && g.get("clip.use_gelu_erf").and_then(|v| v.as_bool()) != Some(true)
    {
        return Err(Error::Unsupported("mmproj: QuickGELU (clip.use_gelu=false) is not supported".into()));
    }
    // The bounds above make this at most 16 * 2048².
    let area = sz * sz;
    let tpt = tokens_per_tile(sz, patch, m);
    let min_one = tpt + 1;
    if min_one > MAX_MEDIA_TOKENS {
        return Err(Error::Format(format!("mmproj: one llama4 tile needs {min_one} tokens, exceeding MAX_MEDIA_TOKENS ({MAX_MEDIA_TOKENS})")));
    }
    let cap = tile_cap(t, tpt, MAX_MEDIA_TOKENS);
    let size = preprocess::SizeRule { align: sz, min_pixels: area, max_pixels: cap * area, round_half_even: false };
    Ok((m, size))
}

pub(super) fn set_token_limits(c: &mut VisionConfig, max_tiles: usize, min: Option<usize>, max: Option<usize>) -> Result<()> {
    if min.is_some() {
        return Err(Error::Unsupported(
            "--image-min-tokens is not supported by the llama4 projector (tiles use fixed image_size; use --image-max-tokens)".into(),
        ));
    }
    let Some(max) = max else { return Ok(()) };
    let tpt = tokens_per_tile(c.size.align, c.patch_size, c.n_merge);
    check_token_cap(tpt, max)?;
    let cap = tile_cap(max_tiles, tpt, max);
    c.size.max_pixels = c.size.min_pixels * cap;
    Ok(())
}

fn tokens_per_tile(side: usize, patch: usize, merge: usize) -> usize {
    (side / patch / merge).pow(2)
}

fn token_count(tiles: usize, tpt: usize) -> Option<usize> {
    let rows = if tiles == 1 { 1 } else { tiles.checked_add(1)? };
    rows.checked_mul(tpt.checked_add(1)?)
}

fn check_token_cap(tpt: usize, max: usize) -> Result<()> {
    let min_one = tpt + 1;
    if max < min_one {
        return Err(Error::InvalidArgument(format!("--image-max-tokens ({max}) is below one llama4 tile ({min_one} tokens)")));
    }
    Ok(())
}

fn tile_cap(max_tiles: usize, tpt: usize, max_tokens: usize) -> usize {
    (max_tokens / (tpt + 1)).saturating_sub(1).clamp(1, max_tiles)
}

pub(super) fn tokens_for(c: &VisionConfig, tw: usize, th: usize) -> usize {
    let s = c.size.align;
    if s == 0 || c.patch_size == 0 || c.n_merge == 0 || tw == 0 || th == 0 || !tw.is_multiple_of(s) || !th.is_multiple_of(s) {
        return 0;
    }
    (tw / s).checked_mul(th / s).and_then(|tiles| token_count(tiles, tokens_per_tile(s, c.patch_size, c.n_merge))).unwrap_or(0)
}

pub(super) fn canvas_pixels(tw: usize, th: usize) -> Result<usize> {
    let px = tw.checked_mul(th).ok_or_else(|| Error::InvalidArgument("llama4 image canvas size overflow".into()))?;
    if px > MAX_PIXELS {
        return Err(Error::InvalidArgument(format!("llama4 image canvas {tw}x{th} ({px} pixels) exceeds MAX_PIXELS ({MAX_PIXELS})")));
    }
    Ok(px)
}

pub(super) fn target(c: &VisionConfig, w: usize, h: usize) -> Result<(usize, usize)> {
    if w == 0 || h == 0 {
        return Err(Error::InvalidArgument(format!("cannot size a {w}x{h} image")));
    }
    let s = c.size.align;
    if s == 0 || c.size.min_pixels == 0 || c.size.max_pixels < c.size.min_pixels {
        return Err(Error::InvalidArgument("invalid llama4 image sizing rule".into()));
    }
    let cap = c.size.max_pixels / c.size.min_pixels;
    let mut best = (true, f64::INFINITY, usize::MAX, s, s);
    for ty in 1..=cap {
        for tx in 1..=cap / ty {
            let (tw, th) = (tx * s, ty * s);
            let scale = (tw as f64 / w as f64).min(th as f64 / h as f64);
            // Prefer the smallest scale >= 1, then the largest scale below 1.
            let shrink = scale < 1.0;
            let score = if shrink { -scale } else { scale };
            let candidate = (shrink, score, tx * ty, tw, th);
            if candidate < best {
                best = candidate;
            }
        }
    }
    let (_, _, _, tw, th) = best;
    canvas_pixels(tw, th)?;
    Ok((tw, th))
}

type Norm<T = Array> = (T, T);

struct Layer<T = Array, L = Linear> {
    ln1: Norm<T>,
    q: L,
    k: L,
    v: L,
    out: L,
    ln2: Norm<T>,
    up: L,
    down: L,
}

pub(super) struct Llama4Vit<T = Array, L = Linear> {
    patch: L,
    cls: T,
    pos: T,
    pre_ln: Option<Norm<T>>,
    post_ln: Option<Norm<T>>,
    layers: Vec<Layer<T, L>>,
    mlp1: L,
    mlp2: L,
    fc: L,
    rope: (T, T),
    separators: Option<T>,
    pub(super) max_tiles: usize,
}

fn shape_error(name: &str, got: &[usize], want: &[usize]) -> Error {
    Error::Format(format!("mmproj: {name} has shape {got:?}, expected {want:?}"))
}

fn shape(g: &impl ProjectorWeights, name: &str) -> Result<Vec<usize>> {
    Ok(g.tensor_info(name)?.shape())
}

fn check_shape(g: &impl ProjectorWeights, name: &str, want: &[usize]) -> Result<()> {
    let got = shape(g, name)?;
    if got != want {
        return Err(shape_error(name, &got, want));
    }
    Ok(())
}

fn float<W: ProjectorWeights>(g: &W, name: &str, want: &[usize]) -> Result<W::Tensor> {
    check_shape(g, name, want)?;
    g.tensor_f32(name)
}

fn linear<W: ProjectorWeights>(g: &W, name: &str, want: [usize; 2], allow_bias: bool) -> Result<W::Linear> {
    check_shape(g, &format!("{name}.weight"), &want)?;
    let bias_name = format!("{name}.bias");
    let bias = allow_bias && g.has(&bias_name);
    if bias {
        check_shape(g, &bias_name, &[want[0]])?;
    }
    g.linear(name, bias)
}

fn norm<W: ProjectorWeights>(g: &W, name: &str, width: usize, zero: &W::Tensor) -> Result<Norm<W::Tensor>>
where
    W::Tensor: Clone, {
    let bias = format!("{name}.bias");
    Ok((float(g, &format!("{name}.weight"), &[width])?, if g.has(&bias) { float(g, &bias, &[width])? } else { zero.clone() }))
}

fn rope_tables(grid: usize, head_dim: usize, theta: f64, dev: Device) -> Result<(Array, Array)> {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv = reference::rope::default_inv_freq(half, theta);
    let freq: Vec<_> = inv.iter().chain(&inv).copied().collect();
    let mut positions = Vec::with_capacity((grid * grid + 1) * half);
    for y in 1..=grid {
        for x in 1..=grid {
            positions.extend(std::iter::repeat_n(x as u32, quarter));
            positions.extend(std::iter::repeat_n(y as u32, quarter));
        }
    }
    positions.extend(std::iter::repeat_n(0, half));
    crate::rope::position_tables(&positions, &freq, dev)
}

impl<T: TensorShape + Clone, L: LinearShape> Llama4Vit<T, L> {
    pub(super) fn load(g: &impl ProjectorWeights<Tensor = T, Linear = L>, c: &VisionConfig, dev: Device) -> Result<Self> {
        let (d, p, f) = (c.n_embd, c.patch_size, c.n_ff);
        let grid = c.size.align / p;
        let patch_name = "v.patch_embd.weight";
        let flat = [d, 3 * p * p];
        let patch = if shape(g, patch_name)?.len() == 4 {
            check_shape(g, patch_name, &[d, 3, p, p])?;
            g.dense(g.tensor(patch_name)?.reshape(&flat)?, None)
        } else {
            linear(g, "v.patch_embd", flat, false)?
        };
        let cls = float(g, "v.class_embd", &[d])?.reshape(&[1, d])?;
        let pos = float(g, "v.position_embd.weight", &[grid * grid + 1, d])?;
        let zero = g.generated(&[d], || Array::scalar(0.0, dev)?.try_broadcast_to(&[d]))?;
        let optional_norm =
            |n: &str| (g.has(&format!("{n}.weight")) || g.has(&format!("{n}.bias"))).then(|| norm(g, n, d, &zero)).transpose();
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("v.blk.{i}");
            let project = |n: &str, dims| linear(g, &format!("{b}.{n}"), dims, true);
            layers.push(Layer {
                ln1: norm(g, &format!("{b}.ln1"), d, &zero)?,
                q: project("attn_q", [d, d])?,
                k: project("attn_k", [d, d])?,
                v: project("attn_v", [d, d])?,
                out: project("attn_out", [d, d])?,
                ln2: norm(g, &format!("{b}.ln2"), d, &zero)?,
                up: project("ffn_up", [f, d])?,
                down: project("ffn_down", [d, f])?,
            });
        }
        let merge = c
            .n_merge
            .checked_mul(c.n_merge)
            .and_then(|m| m.checked_mul(d))
            .ok_or_else(|| Error::Format("mmproj: llama4 pixel shuffle width overflow".into()))?;
        let hidden = shape(g, "mm.model.mlp.1.weight")?.first().copied().unwrap_or(0);
        let out = shape(g, "mm.model.mlp.2.weight")?.first().copied().unwrap_or(0);
        Ok(Self {
            patch,
            cls,
            pos,
            layers,
            pre_ln: optional_norm("v.pre_ln")?,
            post_ln: optional_norm("v.post_ln")?,
            mlp1: linear(g, "mm.model.mlp.1", [hidden, merge], false)?,
            mlp2: linear(g, "mm.model.mlp.2", [out, hidden], false)?,
            fc: linear(g, "mm.model.fc", [c.projection_dim, out], false)?,
            rope: g.generated_pair(&[(grid * grid + 1), c.head_dim() / 2], || {
                rope_tables(grid, c.head_dim(), c.rope_theta, dev)
            })?,
            separators: None,
            max_tiles: c.size.max_pixels / c.size.min_pixels,
        })
    }

}

pub(super) fn capture_separators(model: &crate::nn::LlamaModel, tok: &crate::tokenizer::Tokenizer) -> Result<Array> {
    let mut ids = [0; 4];
    // The first three rows go into the projected span. The end marker remains a host token.
    for (slot, token) in ids.iter_mut().zip(SEPARATORS.into_iter().chain(["<|image_end|>"])) {
        *slot = tok.token_to_id(token).ok_or_else(|| Error::Format(format!("--mmproj: the tokenizer has no {token} token")))?;
    }
    let rows = model.embed.forward(&ids, model.device)?.try_astype(Dtype::F32)?.try_contiguous()?;
    rows.eval()?;
    Ok(rows)
}

impl Llama4Vit {
    pub(super) fn set_separators(&mut self, rows: Option<Array>) {
        self.separators = rows;
    }

    fn tile(&self, c: &VisionConfig, img: &RgbImage, dev: Device, exec: ExecMode) -> Result<Array> {
        let (p, r, s) = (c.patch_size, c.n_merge, c.size.align);
        let (grid, d, hd) = (s / p, c.n_embd, c.head_dim());
        let (patches, k) = (grid * grid, 3 * p * p);
        let n = patches + 1;
        let mm = if exec == ExecMode::Fast { MatmulImpl::Fast } else { MatmulImpl::Exact };
        let planar = preprocess::normalize_planar(img, c.mean, c.std);
        let mut rows = Vec::with_capacity(patches * k);
        for py in 0..grid {
            for px in 0..grid {
                for ch in 0..3 {
                    for ky in 0..p {
                        let start = ch * s * s + (py * p + ky) * s + px * p;
                        rows.extend_from_slice(&planar[start..start + p]);
                    }
                }
            }
        }
        let rows = self.patch.forward_with(&Array::from_slice(&rows, &[patches, k], dev)?, mm)?;
        let mut x = Array::try_concatenate(&[&rows, &self.cls], 0)?.try_binary(&self.pos, BinaryOp::Add)?;
        if let Some((w, b)) = &self.pre_ln {
            x = x.try_layer_norm(w, b, c.eps)?;
        }
        let head = |a: Array| a.try_reshape(&[1, n, c.n_head, hd])?.try_transpose(&[0, 2, 1, 3]);
        let (cos, sin) = &self.rope;
        let scale = reference::ops::div(1.0, reference::ops::sqrt(hd as f32));
        for l in &self.layers {
            let hn = x.try_layer_norm(&l.ln1.0, &l.ln1.1, c.eps)?;
            let q = head(l.q.forward_with(&hn, mm)?)?.try_rope(cos, sin, true)?;
            let k = head(l.k.forward_with(&hn, mm)?)?.try_rope(cos, sin, true)?;
            let v = head(l.v.forward_with(&hn, mm)?)?;
            let a = bidirectional_attention_unbiased(&q, &k, &v, scale, AttnMask::None, exec)?;
            let a = a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[n, d])?;
            x = x.try_binary(&l.out.forward_with(&a, mm)?, BinaryOp::Add)?;
            let hn = x.try_layer_norm(&l.ln2.0, &l.ln2.1, c.eps)?;
            let act = apply_gelu_variant(&l.up.forward_with(&hn, mm)?, GeluVariant::Erf)?;
            x = x.try_binary(&l.down.forward_with(&act, mm)?, BinaryOp::Add)?;
        }
        if let Some((w, b)) = &self.post_ln {
            x = x.try_layer_norm(w, b, c.eps)?;
        }
        let m = grid / r;
        let x = x
            .try_slice(0, 0, patches)?
            .try_reshape(&[m, r, m, r, d])?
            .try_transpose(&[0, 2, 1, 3, 4])?
            .try_contiguous()?
            .try_reshape(&[m * m, r * r * d])?;
        let x = apply_gelu_variant(&self.mlp1.forward_with(&x, mm)?, GeluVariant::Erf)?;
        let x = apply_gelu_variant(&self.mlp2.forward_with(&x, mm)?, GeluVariant::Erf)?;
        let tile = self.fc.forward_with(&x, mm)?.try_astype(Dtype::F32)?;
        crate::eval(&[&tile])?;
        Ok(tile)
    }

    pub(super) fn encode_tiles(&self, c: &VisionConfig, tiles: &[RgbImage], dev: Device, exec: ExecMode) -> Result<Vec<Array>> {
        let s = c.size.align;
        if tiles.is_empty() || tiles.len() > self.max_tiles + 1 {
            return Err(Error::InvalidArgument(format!("llama4: expected 1..={} tiles, got {}", self.max_tiles + 1, tiles.len())));
        }
        tiles
            .iter()
            .map(|tile| {
                if tile.width as usize != s || tile.height as usize != s || tile.pixels.len() != s * s * 3 {
                    return Err(Error::InvalidArgument(format!("llama4: expected a {s}x{s} RGB tile")));
                }
                self.tile(c, tile, dev, exec)
            })
            .collect()
    }

    pub(super) fn encode(
        &self,
        c: &VisionConfig,
        img: &RgbImage,
        thumbnail: Option<&RgbImage>,
        dev: Device,
        exec: ExecMode,
    ) -> Result<ImageEmbedding> {
        let sep = self.separators.as_ref().ok_or_else(|| {
            Error::InvalidArgument("mmproj: llama4 separator embeddings not attached (attach via vision::attach or call encode_tiles)".into())
        })?;
        let (w, h, s) = (img.width as usize, img.height as usize, c.size.align);
        let px = canvas_pixels(w, h)?;
        let nx = tokens_for(c, w, h);
        let (tx, ty) = (w / s, h / s);
        if nx == 0 || nx > MAX_MEDIA_TOKENS || px > c.size.max_pixels || img.pixels.len() != px * 3 || thumbnail.is_some() != (tx * ty > 1) {
            return Err(Error::InvalidArgument(format!("llama4: invalid pre-sized canvas {w}x{h} or thumbnail")));
        }
        let (x, y, im) = (sep.try_slice(0, 0, 1)?, sep.try_slice(0, 1, 2)?, sep.try_slice(0, 2, 3)?);
        let mut rows = Vec::new();
        if let Some(thumbnail) = thumbnail {
            for row in 0..ty {
                for col in 0..tx {
                    if col > 0 {
                        rows.push(x.clone());
                    }
                    let tile = preprocess::crop_tile(img, col * s, row * s, s);
                    rows.push(self.tile(c, &tile, dev, exec)?);
                }
                rows.push(y.clone());
            }
            rows.push(im);
            rows.extend(self.encode_tiles(c, std::slice::from_ref(thumbnail), dev, exec)?);
        } else {
            rows.push(im);
            rows.push(self.tile(c, img, dev, exec)?);
        }
        let embeds = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0)?.try_contiguous()?;
        crate::eval(&[&embeds])?;
        Ok(ImageEmbedding { embeds, nx, ny: 1 })
    }
}
