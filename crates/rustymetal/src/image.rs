//! Image decoding for vision input: PNG, JPEG, GIF (first frame), BMP and WebP to packed RGB8,
//! pixel-for-pixel as the reference server decodes them (docs/VISION.md §2), except lossy WebP,
//! which follows libwebp (the reference's ffmpeg route is machine dependent).
//!
//! - JPEG follows libjpeg-turbo's default arithmetic (islow integer IDCT, "fancy" triangle
//!   chroma upsampling, 16-bit fixed-point YCbCr), which the reference reproduces exactly.
//! - PNG / GIF / BMP convert to RGB as the reference does: alpha dropped, gray replicated.
//! - WebP follows libwebp for static RGB8. Animated WebP composites before dropping alpha.
//! - TGA, PSD, HDR, PIC and PNM are recognised and refused by name.
//!
//! Every decoder reads through a bounds-checked [`Reader`], caps the image size before it
//! allocates ([`MAX_DIM`], [`MAX_PIXELS`]) and returns `Err` on corrupt input; nothing panics.

mod bmp;
mod gif;
pub(crate) mod inflate;
pub(crate) mod jpeg;
mod jpeg_huff;
mod jpeg_idct;
mod png;
pub(crate) use png::{ADAM7, paeth};
mod webp;
pub(crate) use webp::src_over;

use crate::{Error, Result};

/// Largest accepted width or height.
pub const MAX_DIM: usize = 1 << 16;
/// Largest accepted pixel count (32 Mi pixels, 96 MiB of RGB).
pub const MAX_PIXELS: usize = 1 << 25;
/// Largest number of frames one image can expand to.
pub const MAX_FRAMES: usize = 32;
/// Largest total number of decoded pixels in a frame sequence.
pub const MAX_TOTAL_PIXELS: usize = MAX_PIXELS;

/// Header metadata. Static formats, including the GIF first-frame path, report one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: usize,
    pub height: usize,
    pub frame_count: usize,
    pub animated: bool,
}

/// A decoded image: `width * height` pixels, row-major, 3 bytes (R, G, B) each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Container formats recognised from the leading bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Jpeg,
    Png,
    Gif,
    Bmp,
    WebP,
    Psd,
    Hdr,
    Pic,
    Pnm,
    Tga,
    Unknown,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Jpeg => "JPEG",
            Format::Png => "PNG",
            Format::Gif => "GIF",
            Format::Bmp => "BMP",
            Format::WebP => "WebP",
            Format::Psd => "PSD",
            Format::Hdr => "HDR (Radiance)",
            Format::Pic => "PIC (Softimage)",
            Format::Pnm => "PNM",
            Format::Tga => "TGA",
            Format::Unknown => "unknown",
        }
    }
}

/// Recognise the format of an encoded image from its magic bytes (TGA by its header fields, as it has none).
pub fn detect(b: &[u8]) -> Format {
    let at = |i: usize, m: &[u8]| b.len() >= i + m.len() && &b[i..i + m.len()] == m;
    if at(0, b"\xff\xd8") {
        Format::Jpeg
    } else if at(0, b"\x89PNG\r\n\x1a\n") {
        Format::Png
    } else if at(0, b"GIF87a") || at(0, b"GIF89a") {
        Format::Gif
    } else if at(0, b"BM") {
        Format::Bmp
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        Format::WebP
    } else if at(0, b"8BPS") {
        Format::Psd
    } else if at(0, b"#?RADIANCE\n") || at(0, b"#?RGBE\n") {
        Format::Hdr
    } else if at(0, b"\x53\x80\xf6\x34") && at(88, b"PICT") {
        Format::Pic
    } else if b.len() >= 2 && b[0] == b'P' && (b[1] == b'5' || b[1] == b'6') {
        Format::Pnm
    } else if looks_like_tga(b) {
        Format::Tga
    } else {
        Format::Unknown
    }
}

fn looks_like_tga(b: &[u8]) -> bool {
    if b.len() < 18 {
        return false;
    }
    let (cmap, kind) = (b[1], b[2]);
    if cmap > 1 {
        return false;
    }
    let kind_ok = if cmap == 1 { matches!(kind, 1 | 9) } else { matches!(kind, 2 | 3 | 10 | 11) };
    let w = u16::from_le_bytes([b[12], b[13]]);
    let h = u16::from_le_bytes([b[14], b[15]]);
    let bits = b[16];
    let bits_ok = if cmap == 1 { matches!(bits, 8 | 16) } else { matches!(bits, 8 | 15 | 16 | 24 | 32) };
    kind_ok && w > 0 && h > 0 && bits_ok
}

/// Decode an encoded image to RGB8 (at most [`MAX_PIXELS`] pixels).
pub fn decode(b: &[u8]) -> Result<RgbImage> {
    decode_with_limit(b, MAX_PIXELS)
}

/// Decode an encoded image to RGB8, refusing images of more than `max_pixels` pixels (and more
/// than [`MAX_PIXELS`]) before anything of that size is allocated.
pub fn decode_with_limit(b: &[u8], max_pixels: usize) -> Result<RgbImage> {
    let m = max_pixels.min(MAX_PIXELS);
    match detect(b) {
        Format::Jpeg => jpeg::decode(b, m),
        Format::Png => png::decode(b, m),
        Format::Gif => gif::decode(b, m),
        Format::Bmp => bmp::decode(b, m),
        Format::WebP => webp::parse(b)?.decode(m),
        f => Err(unsupported(f)),
    }
}

fn unsupported(format: Format) -> Error {
    const SUPPORTED: &str = "(supported: JPEG, PNG, GIF, BMP, WebP)";
    if format == Format::Unknown {
        Error::Unsupported(format!("unsupported image format {SUPPORTED}"))
    } else {
        Error::Unsupported(format!("{} images are not supported {SUPPORTED}", format.name()))
    }
}

/// Read image dimensions and count animation frames without decoding pixels.
pub fn info(b: &[u8]) -> Result<ImageInfo> {
    if detect(b) == Format::WebP {
        return webp::parse(b)?.info();
    }
    let (width, height) = dimensions(b)?;
    Ok(ImageInfo { width, height, frame_count: 1, animated: false })
}

/// Decode ordered, composited RGB8 frames under the default frame and pixel limits.
pub fn decode_frames(b: &[u8]) -> Result<Vec<RgbImage>> {
    decode_frames_with_limits(b, MAX_FRAMES, MAX_PIXELS, MAX_TOTAL_PIXELS)
}

/// Decode ordered RGB8 frames, clamping the caller's limits to the image decoder's hard caps.
/// Static inputs (including GIF's first-frame path) return one image.
pub fn decode_frames_with_limits(b: &[u8], max_frames: usize, max_px_per_frame: usize, max_total_px: usize) -> Result<Vec<RgbImage>> {
    let mut frames = Vec::new();
    visit_frames(b, max_frames, max_px_per_frame, max_total_px, |_, frame| {
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

pub(crate) fn visit_frames(
    b: &[u8],
    max_frames: usize,
    max_px_per_frame: usize,
    max_total_px: usize,
    mut visit: impl FnMut(usize, RgbImage) -> Result<()>,
) -> Result<()> {
    check_max_frames(max_frames)?;
    let max_px = max_px_per_frame.min(MAX_PIXELS);
    let max_total = max_total_px.min(MAX_TOTAL_PIXELS);
    if detect(b) == Format::WebP {
        return webp::parse(b)?.visit(max_frames.min(MAX_FRAMES), max_px, max_total, visit);
    }
    visit(0, decode_with_limit(b, max_px.min(max_total))?)
}

pub(crate) fn check_max_frames(max_frames: usize) -> Result<()> {
    if max_frames == 0 {
        return Err(Error::InvalidArgument("image: max_frames must be at least 1".into()));
    }
    Ok(())
}

pub(crate) fn check_frame_limits(info: &ImageInfo, max_frames: usize, max_px: usize, max_total: usize) -> Result<()> {
    let ImageInfo { width: w, height: h, frame_count: n, animated } = *info;
    let limit = max_frames.min(MAX_FRAMES);
    if n > limit {
        return Err(Error::InvalidArgument(format!("animated WebP has {n} frames (at most {limit})")));
    }
    if !animated {
        return check_dims(w, h, max_px.min(max_total));
    }
    // Validate the canvas edges before multiplying the 24-bit VP8X dimensions.
    check_dims(w, h, usize::MAX)?;
    let canvas = w * h;
    let limit_error = |px, cap| Error::InvalidArgument(format!(
        "animated WebP {w}x{h} x {n} frames ({px} pixels) exceeds the limit ({cap} pixels)"
    ));
    if canvas > max_px {
        return Err(limit_error(canvas, max_px));
    }
    let total = n.checked_mul(canvas);
    if total.is_none_or(|px| px > max_total) {
        return Err(limit_error(total.unwrap_or(usize::MAX), max_total));
    }
    Ok(())
}

/// The `(width, height)` an encoded image declares, read from its header without decoding it
/// (callers budget an image before paying for its pixels). Same formats as [`decode`].
pub fn dimensions(b: &[u8]) -> Result<(usize, usize)> {
    let mut r = Reader::new(b);
    let (w, h) = match detect(b) {
        Format::Png => {
            r.seek(16)?;
            (r.u32be()? as usize, r.u32be()? as usize)
        }
        Format::Gif => {
            r.seek(6)?;
            (r.u16le()? as usize, r.u16le()? as usize)
        }
        Format::Bmp => {
            r.seek(14)?;
            if r.u32le()? == 12 {
                (r.u16le()? as usize, r.u16le()? as usize)
            } else {
                let w = r.u32le()? as i32;
                let h = r.u32le()? as i32;
                (w.max(0) as usize, h.unsigned_abs() as usize)
            }
        }
        Format::Jpeg => {
            r.seek(2)?;
            loop {
                let mut m = r.u8()?;
                while m != 0xff {
                    m = r.u8()?;
                }
                let mut kind = r.u8()?;
                while kind == 0xff {
                    kind = r.u8()?;
                }
                if matches!(kind, 0x01 | 0xd0..=0xd8) {
                    continue;
                }
                if kind == 0xd9 || kind == 0xda {
                    return Err(bad("JPEG without a frame header"));
                }
                let len = r.u16be()? as usize;
                if matches!(kind, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
                    r.u8()?;
                    let h = r.u16be()? as usize;
                    break (r.u16be()? as usize, h);
                }
                r.take(len.checked_sub(2).ok_or_else(|| bad("bad JPEG segment length"))?)?;
            }
        }
        Format::WebP => return webp::parse(b)?.dimensions(),
        f => return Err(unsupported(f)),
    };
    if w == 0 || h == 0 {
        return Err(bad("zero image dimension"));
    }
    Ok((w, h))
}

pub(crate) fn bad(msg: &str) -> Error {
    Error::Format(format!("image: {msg}"))
}

pub(crate) fn check_dims(w: usize, h: usize, max_px: usize) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(bad("zero image dimension"));
    }
    if w > MAX_DIM || h > MAX_DIM || w.checked_mul(h).is_none_or(|px| px > max_px) {
        return Err(Error::InvalidArgument(format!("image {w}x{h} exceeds the limit ({MAX_DIM} pixels per edge, {max_px} pixels)")));
    }
    Ok(())
}

/// Bounds-checked byte reader.
pub(crate) struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }
    pub(crate) fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }
    pub(crate) fn seek(&mut self, pos: usize) -> Result<()> {
        if pos > self.b.len() {
            return Err(bad("seek past end of data"));
        }
        self.pos = pos;
        Ok(())
    }
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(bad("unexpected end of data"));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn u16be(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    }
    pub(crate) fn u16le(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    pub(crate) fn u32be(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
    pub(crate) fn u32le(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

/// Allocate an exactly sized decoded/preprocessed buffer with a recoverable OOM.
pub(crate) fn try_vec<T>(len: usize) -> Result<Vec<T>> {
    let bytes = len.checked_mul(std::mem::size_of::<T>())
        .ok_or(crate::Error::Allocation { bytes: usize::MAX })?;
    #[cfg(test)]
    BUFFER_ALLOCATION_FAILURE.with(|remaining| {
        if let Some(left) = remaining.get() {
            if left == 0 {
                return Err(crate::Error::Allocation { bytes });
            }
            remaining.set(Some(left - 1));
        }
        Ok(())
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| crate::Error::Allocation { bytes })?;
    Ok(out)
}

pub(crate) fn try_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut out = try_vec(len)?;
    out.resize(len, value);
    Ok(out)
}

#[cfg(test)]
thread_local! {
    static BUFFER_ALLOCATION_FAILURE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_buffer_alloc_failure<T>(after: usize, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            BUFFER_ALLOCATION_FAILURE.set(self.0);
        }
    }
    let _reset = Reset(BUFFER_ALLOCATION_FAILURE.replace(Some(after)));
    f()
}
