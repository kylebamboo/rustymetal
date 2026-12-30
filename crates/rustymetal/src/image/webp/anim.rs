//! Animated WebP frame validation and integer RGBA compositing (RFC 9649 §2.7.1).

use super::{chunk, u24, vp8, vp8l, Stream};
use crate::image::{bad, check_frame_limits, ImageInfo, RgbImage};
use crate::{Error, Result};

const MAX_ANMF_SUBCHUNKS: usize = 64;

pub(super) struct Animation<'a> {
    pub w: usize,
    pub h: usize,
    pub bg: [u8; 4],
    pub frames: Vec<&'a [u8]>,
}

pub(super) struct Frame<'a> {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    flags: u8,
    stream: Stream<'a>,
    alpha: Option<Alpha<'a>>,
}

struct Alpha<'a> {
    method: u8,
    filter: u8,
    data: &'a [u8],
}

impl<'a> Alpha<'a> {
    fn parse(d: &'a [u8], w: usize, h: usize) -> Result<Self> {
        let (&flags, data) = d.split_first().ok_or_else(|| bad("bad WebP ALPH chunk"))?;
        let method = flags & 3;
        if method > 1 {
            return Err(Error::Unsupported("animated WebP ALPH compression method is not supported".into()));
        }
        if data.is_empty() || (method == 0 && w.checked_mul(h).is_none_or(|n| data.len() < n)) {
            return Err(bad("truncated WebP ALPH data"));
        }
        Ok(Self { method, filter: (flags >> 2) & 3, data })
    }

    fn decode(&self, w: usize, h: usize) -> Result<Vec<u8>> {
        let mut plane: Vec<u8> = if self.method == 0 {
            self.data[..w * h].to_vec()
        } else {
            vp8l::decode_alpha(self.data, w, h)?
                .into_iter()
                .map(|p| (p >> 8) as u8)
                .collect()
        };
        if self.filter == 0 {
            return Ok(plane);
        }
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let predictor = match (x, y, self.filter) {
                    (0, 0, _) => 0,
                    (0, _, _) => plane[i - w],
                    (_, 0, _) | (_, _, 1) => plane[i - 1],
                    (_, _, 2) => plane[i - w],
                    _ => (i32::from(plane[i - 1]) + i32::from(plane[i - w]) - i32::from(plane[i - w - 1]))
                        .clamp(0, 255) as u8,
                };
                plane[i] = plane[i].wrapping_add(predictor);
            }
        }
        Ok(plane)
    }
}

impl<'a> Frame<'a> {
    fn parse(d: &'a [u8], cw: usize, ch: usize) -> Result<Self> {
        let invalid_frame = || bad("bad WebP ANMF chunk");
        let (x, y) = (u24(&d[..3]) * 2, u24(&d[3..6]) * 2);
        let (w, h) = (u24(&d[6..9]) + 1, u24(&d[9..12]) + 1);
        if x.checked_add(w).is_none_or(|end| end > cw) || y.checked_add(h).is_none_or(|end| end > ch) {
            return Err(bad("WebP frame outside the canvas"));
        }
        // Bytes 12..15 hold the duration. Extraction uses frame order.
        let flags = d[15];
        let mut rest = &d[16..];
        let (mut alpha, mut stream) = (None, None);
        let mut count = 0;
        while !rest.is_empty() {
            count += 1;
            if count > MAX_ANMF_SUBCHUNKS {
                return Err(invalid_frame());
            }
            let (id, data) = chunk(&mut rest).ok_or_else(invalid_frame)?;
            match id {
                b"VP8X" | b"ANIM" | b"ANMF" => return Err(invalid_frame()),
                b"ALPH" => {
                    if alpha.is_some() || stream.is_some() {
                        return Err(bad("bad WebP ALPH chunk"));
                    }
                    alpha = Some(Alpha::parse(data, w, h)?);
                }
                b"VP8 " | b"VP8L" => {
                    if stream.is_some() {
                        return Err(invalid_frame());
                    }
                    stream = Some(if id == b"VP8 " {
                        Stream::Lossy(data)
                    } else {
                        if alpha.is_some() {
                            return Err(bad("bad WebP ALPH chunk"));
                        }
                        Stream::Lossless(data)
                    });
                }
                _ => {}
            }
        }
        let stream = stream.ok_or_else(invalid_frame)?;
        if stream.dimensions()? != (w, h) {
            return Err(bad("WebP frame size differs from ANMF header"));
        }
        Ok(Self { x, y, w, h, flags, stream, alpha })
    }

    fn render(&self, canvas: &mut [[u8; 4]], stride: usize) -> Result<()> {
        let overwrite = self.flags & 2 != 0;
        let mut put = |i: usize, src: [u8; 4]| {
            let dst = &mut canvas[(self.y + i / self.w) * stride + self.x + i % self.w];
            *dst = if overwrite { src } else { src_over(src, *dst) };
        };
        match self.stream {
            Stream::Lossless(d) => {
                for (i, p) in vp8l::decode_argb(d, self.w, self.h)?.into_iter().enumerate() {
                    let [a, r, g, b] = p.to_be_bytes();
                    put(i, [r, g, b, a]);
                }
            }
            Stream::Lossy(d) => {
                let alpha = self.alpha.as_ref().map(|a| a.decode(self.w, self.h)).transpose()?;
                let (_, _, rgb) = vp8::decode(d, self.w * self.h)?;
                for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                    put(i, [p[0], p[1], p[2], alpha.as_ref().map_or(255, |a| a[i])]);
                }
            }
        }
        Ok(())
    }

    fn dispose(&self, canvas: &mut [[u8; 4]], stride: usize, bg: [u8; 4]) {
        if self.flags & 1 != 0 {
            for y in self.y..self.y + self.h {
                let start = y * stride + self.x;
                canvas[start..start + self.w].fill(bg);
            }
        }
    }
}

pub(crate) fn src_over(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let (sa, da) = (u32::from(src[3]), u32::from(dst[3]));
    if sa == 0 {
        return dst;
    }
    if sa == 255 || da == 0 {
        return src;
    }
    let source_weight = sa * 255;
    let dest_weight = da * (255 - sa);
    let ba = source_weight + dest_weight;
    let color = |c: usize| {
        let numerator = u32::from(src[c]) * source_weight + u32::from(dst[c]) * dest_weight;
        ((numerator + ba / 2) / ba).min(255) as u8
    };
    [color(0), color(1), color(2), ((ba + 127) / 255).min(255) as u8]
}

impl Animation<'_> {
    pub(super) fn first_frame(&self) -> Result<Frame<'_>> {
        let d = self.frames.first().ok_or_else(|| bad("WebP animation has no frames"))?;
        Frame::parse(d, self.w, self.h)
    }

    pub(super) fn validate_frames(&self) -> Result<()> {
        for d in &self.frames {
            Frame::parse(d, self.w, self.h)?;
        }
        Ok(())
    }

    fn check_limits(&self, count: usize, max_frames: usize, max_px: usize, max_total: usize) -> Result<()> {
        let info = ImageInfo { width: self.w, height: self.h, frame_count: count, animated: true };
        check_frame_limits(&info, max_frames, max_px, max_total)
    }

    fn rgb(&self, canvas: &[[u8; 4]]) -> RgbImage {
        let mut pixels = Vec::with_capacity(canvas.len() * 3);
        for p in canvas {
            pixels.extend_from_slice(&p[..3]);
        }
        RgbImage { width: self.w as u32, height: self.h as u32, pixels }
    }

    pub(super) fn decode_first(&self, max_px: usize) -> Result<RgbImage> {
        self.check_limits(1, 1, max_px, max_px)?;
        let frame = self.first_frame()?;
        let mut canvas = vec![self.bg; self.w * self.h];
        frame.render(&mut canvas, self.w)?;
        Ok(self.rgb(&canvas))
    }

    pub(super) fn visit(
        &self,
        max_frames: usize,
        max_px: usize,
        max_total: usize,
        mut visit: impl FnMut(usize, RgbImage) -> Result<()>,
    ) -> Result<()> {
        self.check_limits(self.frames.len(), max_frames, max_px, max_total)?;
        let frames = self.frames.iter().map(|d| Frame::parse(d, self.w, self.h)).collect::<Result<Vec<_>>>()?;
        let mut canvas = vec![self.bg; self.w * self.h];
        for (i, frame) in frames.into_iter().enumerate() {
            frame.render(&mut canvas, self.w)?;
            visit(i, self.rgb(&canvas))?;
            frame.dispose(&mut canvas, self.w, self.bg);
        }
        Ok(())
    }
}
