//! Image preprocessing for the vision encoders (docs/VISION.md §3), host-only and
//! deterministic on every machine: the aspect-preserving target size, the Pillow-compatible
//! separable resampling (f64 filter weights, 22-bit fixed-point passes on RGB8), and the
//! `u8 / 255` + mean / std normalisation to f32 planes.

use crate::image::RgbImage;
use crate::{Error, Result};

/// Resampling filter of the resize step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// Size rule of a projector: align both edges to `align`, keep the pixel count in
/// `[min_pixels, max_pixels]`, rounding half-to-even (`nearbyint`) or half-away (`round`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeRule {
    pub align: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub round_half_even: bool,
}

/// The resized `(width, height)` of a `w x h` image (f32 arithmetic, as the reference).
pub fn target_size(w: usize, h: usize, rule: &SizeRule) -> Result<(usize, usize)> {
    if w == 0 || h == 0 || rule.align == 0 {
        return Err(Error::InvalidArgument(format!("cannot size a {w}x{h} image (align {})", rule.align)));
    }
    let f = rule.align as f32;
    let round = |x: f32| -> f32 {
        if rule.round_half_even { x.round_ties_even() } else { x.round() }
    };
    let by_factor = |x: f32| (round(x / f) as i64 * rule.align as i64).max(rule.align as i64);
    let (wf, hf) = (w as f32, h as f32);
    let mut w_bar = by_factor(wf);
    let mut h_bar = by_factor(hf);
    let (minp, maxp) = (rule.min_pixels as i64, rule.max_pixels as i64);
    if maxp > 0 && h_bar * w_bar > maxp {
        let beta = (hf * wf / maxp as f32).sqrt();
        h_bar = ((hf / beta / f).floor() as i64 * rule.align as i64).max(rule.align as i64);
        w_bar = ((wf / beta / f).floor() as i64 * rule.align as i64).max(rule.align as i64);
    } else if minp > 0 && h_bar * w_bar < minp {
        let beta = (minp as f32 / (hf * wf)).sqrt();
        h_bar = (hf * beta / f).ceil() as i64 * rule.align as i64;
        w_bar = (wf * beta / f).ceil() as i64 * rule.align as i64;
    }
    if w_bar <= 0 || h_bar <= 0 || w_bar > 65536 || h_bar > 65536 {
        return Err(Error::InvalidArgument(format!("resize target {w_bar}x{h_bar} is out of range")));
    }
    Ok((w_bar as usize, h_bar as usize))
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn filter_weight(filter: Filter, x: f64) -> f64 {
    let x = x.abs();
    match filter {
        Filter::Bilinear => {
            if x < 1.0 {
                1.0 - x
            } else {
                0.0
            }
        }
        Filter::Lanczos => {
            let sinc = |v: f64| if v == 0.0 { 1.0 } else { (std::f64::consts::PI * v).sin() / (std::f64::consts::PI * v) };
            if x < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
        }
        Filter::Bicubic => {
            let a = -0.5;
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }
    }
}

fn support(filter: Filter, in_size: usize, out_size: usize) -> f64 {
    let support0 = match filter {
        Filter::Bilinear => 1.0,
        Filter::Bicubic => 2.0,
        Filter::Lanczos => 3.0,
    };
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    support0 * filterscale
}

type Weights = (usize, Vec<(usize, usize)>, Vec<i32>);

/// Per output pixel: first input index, count, and `ksize` fixed-point weights.
fn weights(filter: Filter, in_size: usize, out_size: usize) -> Result<Weights> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = support(filter, in_size, out_size);
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = crate::image::try_vec(out_size)?;
    let mut kk = crate::image::try_filled(out_size * ksize, 0i32)?;
    let mut pre = crate::image::try_filled(ksize, 0f64)?;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let cnt = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for (x, p) in pre.iter_mut().enumerate().take(cnt) {
            let w = filter_weight(filter, (x as f64 + xmin as f64 - center + 0.5) * ss);
            *p = w;
            ww += w;
        }
        for (x, p) in pre.iter_mut().enumerate() {
            let w = if x < cnt && ww != 0.0 { *p / ww } else if x < cnt { *p } else { 0.0 };
            let fx = w * (1u64 << PRECISION_BITS) as f64 + if w < 0.0 { -0.5 } else { 0.5 };
            kk[xx * ksize + x] = fx as i32;
        }
        bounds.push((xmin, cnt));
    }
    Ok((ksize, bounds, kk))
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Resample RGB8 `src` (`w x h`) to `tw x th` (Pillow's two-pass integer algorithm).
pub fn resize(src: &RgbImage, tw: usize, th: usize, filter: Filter) -> Result<RgbImage> {
    let (w, h) = (src.width as usize, src.height as usize);
    if tw == 0 || th == 0 || tw > 65536 || th > 65536 {
        return Err(Error::InvalidArgument(format!("resize target {tw}x{th} is out of range")));
    }
    if src.pixels.len() != w * h * 3 {
        return Err(Error::InvalidArgument("image buffer size does not match its dimensions".into()));
    }
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut cur = crate::image::try_vec(src.pixels.len())?;
    cur.extend_from_slice(&src.pixels);
    let mut cw = w;
    if tw != w {
        let (k, b, wt) = weights(filter, w, tw)?;
        let mut out = crate::image::try_filled(tw * h * 3, 0u8)?;
        for y in 0..h {
            let row = &cur[y * w * 3..(y + 1) * w * 3];
            for (xx, &(xmin, cnt)) in b.iter().enumerate() {
                let kw = &wt[xx * k..xx * k + k];
                let mut ss = [half; 3];
                for (x, &kx) in kw.iter().enumerate().take(cnt) {
                    let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    for c in 0..3 {
                        ss[c] = ss[c].wrapping_add(p[c] as i32 * kx);
                    }
                }
                for c in 0..3 {
                    out[(y * tw + xx) * 3 + c] = clip8(ss[c] >> PRECISION_BITS);
                }
            }
        }
        cur = out;
        cw = tw;
    }
    if th != h {
        let (k, b, wt) = weights(filter, h, th)?;
        let row_elems = cw * 3;
        let mut out = crate::image::try_filled(row_elems * th, 0u8)?;
        let mut acc = crate::image::try_filled(row_elems, 0i32)?;
        for (yy, &(ymin, cnt)) in b.iter().enumerate() {
            acc.fill(half);
            for y in 0..cnt {
                let wy = wt[yy * k + y];
                let r = &cur[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
                for (a, &p) in acc.iter_mut().zip(r) {
                    *a = a.wrapping_add(p as i32 * wy);
                }
            }
            for (o, &a) in out[yy * row_elems..(yy + 1) * row_elems].iter_mut().zip(&acc) {
                *o = clip8(a >> PRECISION_BITS);
            }
        }
        cur = out;
    }
    Ok(RgbImage { width: tw as u32, height: th as u32, pixels: cur })
}

/// `(u8 / 255 - mean) / std` per channel, as channel-planar f32 `[3, h, w]`.
pub fn normalize_planar(img: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let n = img.width as usize * img.height as usize;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in img.pixels.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (px[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    out
}

fn transpose_rgb(src: &RgbImage) -> Result<RgbImage> {
    let (w, h) = (src.width as usize, src.height as usize);
    let mut pixels = crate::image::try_filled(src.pixels.len(), 0)?;
    for y in 0..h {
        for x in 0..w {
            pixels[(x * h + y) * 3..(x * h + y + 1) * 3].copy_from_slice(&src.pixels[(y * w + x) * 3..(y * w + x + 1) * 3]);
        }
    }
    Ok(RgbImage { width: src.height, height: src.width, pixels })
}

fn resize_llama4(src: &RgbImage, w: usize, h: usize, filter: Filter) -> Result<RgbImage> {
    // Shrink the tall axis first when the horizontal pass would create an oversized intermediate.
    if w * src.height as usize <= crate::image::MAX_PIXELS {
        resize(src, w, h, filter)
    } else {
        transpose_rgb(&resize(&transpose_rgb(src)?, h, w, filter)?)
    }
}

pub(super) fn prepare_at(
    c: &super::VisionConfig, image: std::borrow::Cow<'_, RgbImage>, tw: usize, th: usize,
) -> Result<(RgbImage, Option<RgbImage>)> {
    let (w, h) = (image.width as usize, image.height as usize);
    if c.kind != super::ProjectorKind::Llama4 {
        let image = if (w, h) == (tw, th) { image.into_owned() } else { resize(&image, tw, th, c.filter)? };
        return Ok((image, None));
    }
    let px = super::llama4::canvas_pixels(tw, th)?;
    if w == 0 || h == 0 || w.checked_mul(h).filter(|&px| px <= crate::image::MAX_PIXELS)
        .map(|px| px * 3) != Some(image.pixels.len())
    {
        return Err(Error::InvalidArgument("image buffer size does not match its dimensions".into()));
    }
    let s = c.size.align;
    let thumbnail = if (tw, th) == (s, s) { None } else { Some(resize_llama4(&image, s, s, c.filter)?) };
    let (rw, rh) = llama4_inner_size(w, h, tw, th, s);
    let resized = if (rw, rh) == (w, h) { image.into_owned() } else { resize_llama4(&image, rw, rh, c.filter)? };
    if (rw, rh) == (tw, th) {
        return Ok((resized, thumbnail));
    }
    let mut canvas = crate::image::try_filled(px * 3, 0)?;
    for (row, src) in resized.pixels.chunks_exact(rw * 3).enumerate() {
        canvas[row * tw * 3..row * tw * 3 + rw * 3].copy_from_slice(src);
    }
    Ok((RgbImage { width: tw as u32, height: th as u32, pixels: canvas }, thumbnail))
}

pub(super) fn crop_tile(canvas: &RgbImage, x: usize, y: usize, side: usize) -> RgbImage {
    let width = canvas.width as usize;
    let mut pixels = Vec::with_capacity(side * side * 3);
    for row in y..y + side {
        let start = (row * width + x) * 3;
        pixels.extend_from_slice(&canvas.pixels[start..start + side * 3]);
    }
    RgbImage { width: side as u32, height: side as u32, pixels }
}

fn llama4_inner_size(w: usize, h: usize, tw: usize, th: usize, s: usize) -> (usize, usize) {
    let (lim_w, lim_h) = (tw.min(w.max(s)), th.min(h.max(s)));
    if lim_w * h <= lim_h * w {
        (lim_w, (lim_w * h / w).max(1))
    } else {
        ((lim_h * w / h).max(1), lim_h)
    }
}

// All inputs to this planner are bounded by the AVI edge cap and checked projector sizing.
fn resize_peak(w: usize, h: usize, tw: usize, th: usize, filter: Filter) -> usize {
    let weights_bytes = |src, dst| {
        let taps = 2 * support(filter, src, dst).ceil() as usize + 1;
        dst * (size_of::<(usize, usize)>() + taps * size_of::<i32>()) + taps * size_of::<f64>()
    };
    let clone = w * h * 3;
    let horizontal = if w != tw { clone + tw * h * 3 + weights_bytes(w, tw) } else { clone };
    let vertical = if h != th {
        tw * (h + th) * 3 + tw * 3 * size_of::<i32>() + weights_bytes(h, th)
    } else {
        tw * h * 3
    };
    // The caller's source remains alive across both passes.
    clone + horizontal.max(vertical)
}

/// Retained RGB/thumbnail bytes and maximum live frame scratch (including the source).
pub(super) fn video_preparation(
    cfg: &super::VisionConfig, w: usize, h: usize, tw: usize, th: usize,
) -> Result<(usize, usize)> {
    use super::ProjectorKind;
    if cfg.kind != ProjectorKind::Llama4 {
        if tw > 65536 || th > 65536 {
            return Err(Error::InvalidArgument(format!("resize target {tw}x{th} is out of range")));
        }
        let rgb = tw * th * 3;
        let peak = if (w, h) == (tw, th) { rgb } else { resize_peak(w, h, tw, th, cfg.filter) };
        return Ok((rgb, peak));
    }
    let rgb = super::llama4::canvas_pixels(tw, th)? * 3;
    let s = cfg.size.align;
    let src = w * h * 3;
    let llama_resize_peak = |x: usize, y: usize| {
        if x * h <= crate::image::MAX_PIXELS {
            resize_peak(w, h, x, y, cfg.filter)
        } else {
            src + resize_peak(h, w, y, x, cfg.filter).max(2 * x * y * 3)
        }
    };
    let (thumb, thumb_peak) = if (tw, th) == (s, s) { (0, src) } else { (s * s * 3, llama_resize_peak(s, s)) };
    let (rw, rh) = llama4_inner_size(w, h, tw, th, s);
    let resize = if (w, h) == (rw, rh) { src } else { llama_resize_peak(rw, rh) };
    let canvas = if (rw, rh) == (tw, th) {
        rgb
    } else {
        let original = if (rw, rh) == (w, h) { 0 } else { src };
        original + rgb + rw * rh * 3
    };
    Ok((rgb + thumb, thumb_peak.max(thumb + resize.max(canvas))))
}
