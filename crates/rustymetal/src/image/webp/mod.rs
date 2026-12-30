//! WebP decoding to RGB8: RIFF, lossless (VP8L), lossy (VP8), and animated canvases.
//! Static images drop VP8L alpha and skip top-level ALPH; animated frames composite before
//! dropping alpha (docs/VISION.md §2).

mod anim;
pub(crate) use anim::src_over;
mod vp8;
mod vp8_bool;
mod vp8_dsp;
mod vp8_rgb;
mod vp8_tables;
mod vp8l;
mod vp8l_huff;
mod vp8l_xform;

use super::{bad, check_dims, ImageInfo, RgbImage};
use crate::{Error, Result};

const MAX_RIFF_CHUNKS: usize = 4096;

fn u24(b: &[u8]) -> usize {
    b[0] as usize | (b[1] as usize) << 8 | (b[2] as usize) << 16
}

/// Read a chunk from the remaining RIFF or ANMF data, including its even-byte padding.
fn chunk<'a>(b: &mut &'a [u8]) -> Option<(&'a [u8], &'a [u8])> {
    let size = u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) as usize;
    let end = 8usize.checked_add(size)?;
    let data = b.get(8..end)?;
    let id = &b[..4];
    *b = b.get(end.saturating_add(size & 1)..)?;
    Some((id, data))
}

#[derive(Clone, Copy)]
enum Stream<'a> {
    Lossy(&'a [u8]),
    Lossless(&'a [u8]),
}

impl Stream<'_> {
    fn dimensions(self) -> Result<(usize, usize)> {
        match self {
            Self::Lossy(d) => vp8::frame_header(d).map(|(w, h, _)| (w, h)),
            Self::Lossless(d) => vp8l::header(d),
        }
    }
}

pub(super) struct WebP<'a>(Parsed<'a>);

enum Parsed<'a> {
    Static(Stream<'a>, Option<(usize, usize)>),
    Animated(anim::Animation<'a>),
}

fn bad_chunk(id: &[u8]) -> Error {
    bad(match id {
        b"VP8X" => "bad WebP VP8X chunk",
        b"ANIM" => "bad WebP ANIM chunk",
        b"ANMF" => "bad WebP ANMF chunk",
        _ => "truncated WebP chunk",
    })
}

pub(super) fn parse(b: &[u8]) -> Result<WebP<'_>> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return Err(bad("not a WebP file"));
    }
    let riff = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    if riff < 12 {
        return Err(bad("bad WebP RIFF size"));
    }
    let end = riff.saturating_add(8);
    let mut rest = &b[12..end.min(b.len())];
    let (mut canvas, mut bg, mut stream) = (None, None, None);
    let mut animated = false;
    let mut frames = Vec::new();
    let mut count = 0;
    while !rest.is_empty() {
        count += 1;
        if count > MAX_RIFF_CHUNKS {
            return Err(bad("WebP exceeds chunk limit (4096)"));
        }
        let id = rest.get(..4).unwrap_or_default();
        let Some((_, d)) = chunk(&mut rest) else {
            // Historically a static image is complete as soon as its picture is available.
            if !animated && stream.is_some() && !matches!(id, b"VP8X" | b"ANIM" | b"ANMF") {
                break;
            }
            return Err(bad_chunk(id));
        };
        match id {
            b"VP8X" => {
                if d.len() != 10 || canvas.is_some() || stream.is_some() {
                    return Err(bad_chunk(id));
                }
                animated = d[0] & 0x02 != 0;
                canvas = Some((u24(&d[4..7]) + 1, u24(&d[7..10]) + 1));
            }
            b"ANIM" | b"ANMF" if !animated => {
                return Err(bad("WebP animation chunk without VP8X animation flag"));
            }
            b"ANIM" => {
                if d.len() != 6 || bg.is_some() {
                    return Err(bad_chunk(id));
                }
                bg = Some([d[2], d[1], d[0], d[3]]);
            }
            b"ANMF" => {
                if bg.is_none() {
                    return Err(bad_chunk(b"ANIM"));
                }
                if d.len() < 16 {
                    return Err(bad_chunk(id));
                }
                frames.push(d);
            }
            b"VP8 " | b"VP8L" if animated => return Err(bad_chunk(b"ANMF")),
            b"VP8 " => { stream.get_or_insert(Stream::Lossy(d)); }
            b"VP8L" => { stream.get_or_insert(Stream::Lossless(d)); }
            _ => {}
        }
    }
    if animated {
        let (w, h) = canvas.ok_or_else(|| bad_chunk(b"VP8X"))?;
        let bg = bg.ok_or_else(|| bad_chunk(b"ANIM"))?;
        if frames.is_empty() {
            return Err(bad("WebP animation has no frames"));
        }
        if end > b.len() {
            return Err(bad_chunk(b"ANMF"));
        }
        return Ok(WebP(Parsed::Animated(anim::Animation { w, h, bg, frames })));
    }
    stream.map(|s| WebP(Parsed::Static(s, canvas))).ok_or_else(|| bad("WebP file has no image data"))
}

fn static_dims(stream: Stream<'_>, canvas: Option<(usize, usize)>) -> Result<(usize, usize)> {
    let (w, h) = stream.dimensions()?;
    if canvas.is_some_and(|c| c != (w, h)) {
        return Err(bad("WebP canvas size differs from the image size"));
    }
    if w == 0 || h == 0 {
        return Err(bad("zero image dimension"));
    }
    Ok((w, h))
}

impl WebP<'_> {
    pub(super) fn info(&self) -> Result<ImageInfo> {
        let (width, height, frame_count, animated) = match &self.0 {
            Parsed::Static(s, c) => {
                let (w, h) = static_dims(*s, *c)?;
                (w, h, 1, false)
            }
            Parsed::Animated(a) => {
                a.validate_frames()?;
                (a.w, a.h, a.frames.len(), true)
            }
        };
        Ok(ImageInfo { width, height, frame_count, animated })
    }

    pub(super) fn dimensions(&self) -> Result<(usize, usize)> {
        match &self.0 {
            Parsed::Static(s, c) => static_dims(*s, *c),
            Parsed::Animated(a) => {
                a.first_frame()?;
                Ok((a.w, a.h))
            }
        }
    }

    pub(super) fn decode(&self, max_px: usize) -> Result<RgbImage> {
        match &self.0 {
            Parsed::Static(s, c) => {
                let (w, h) = static_dims(*s, *c)?;
                check_dims(w, h, max_px)?;
                let (_, _, pixels) = match s {
                    Stream::Lossless(d) => vp8l::decode(d, max_px)?,
                    Stream::Lossy(d) => vp8::decode(d, max_px)?,
                };
                Ok(RgbImage { width: w as u32, height: h as u32, pixels })
            }
            Parsed::Animated(a) => a.decode_first(max_px),
        }
    }

    pub(super) fn visit(
        &self,
        max_frames: usize,
        max_px: usize,
        max_total: usize,
        visit: impl FnMut(usize, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let mut visit = visit;
        match &self.0 {
            Parsed::Static(..) => visit(0, self.decode(max_px.min(max_total))?),
            Parsed::Animated(a) => a.visit(max_frames, max_px, max_total, visit),
        }
    }
}
