//! Bounded APNG parsing and ordered RGB8 canvas output for encoded video.

mod inflate;
mod raster;

use super::*;
use crate::image::{src_over, try_filled, try_vec};

pub(crate) const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_APNG_CHUNKS: usize = 8192;
const CHUNK_LIMIT_ERROR: &str = "video: APNG chunk count exceeds 8192";

fn malformed() -> Error {
    Error::Format("video: malformed APNG container".into())
}

fn malformed_zlib() -> Error {
    Error::Format("video: malformed APNG zlib stream".into())
}

fn unsupported() -> Error {
    Error::Unsupported("video: unsupported APNG feature".into())
}

/// Commit once the declared count is reachable, even if the remainder of acTL is truncated.
pub(crate) fn is_animated_png(bytes: impl Iterator<Item = u8>) -> bool {
    fn probe(mut bytes: impl Iterator<Item = u8>) -> Option<bool> {
        fn word(bytes: &mut impl Iterator<Item = u8>) -> Option<[u8; 4]> {
            Some([bytes.next()?, bytes.next()?, bytes.next()?, bytes.next()?])
        }

        if !bytes.by_ref().take(8).eq(PNG_SIGNATURE.iter().copied())
            || word(&mut bytes)? != 13u32.to_be_bytes()
            || &word(&mut bytes)? != b"IHDR"
        {
            return None;
        }
        bytes.nth(16)?; // IHDR body and CRC.
        for _ in 1..MAX_APNG_CHUNKS {
            let len = u32::from_be_bytes(word(&mut bytes)?) as usize;
            let kind = word(&mut bytes)?;
            if len > MAX_ENCODED || matches!(&kind, b"IDAT" | b"IEND") {
                return None;
            }
            if &kind == b"acTL" {
                return Some(len == 8 && u32::from_be_bytes(word(&mut bytes)?) >= 2);
            }
            bytes.nth(len + 3)?; // Body and CRC.
        }
        None
    }

    probe(bytes.take(MAX_ENCODED)).unwrap_or(false)
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn chunk<'a>(rest: &mut &'a [u8]) -> Option<(&'a [u8; 4], &'a [u8])> {
    let (header, tail) = rest.split_first_chunk::<8>()?;
    let len = usize::try_from(word(header)).ok()?;
    let (body, tail) = tail.split_at_checked(len)?;
    *rest = tail.get(4..)?; // CRC framing only.
    Some((header.last_chunk::<4>()?, body))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn parse(bytes: &[u8], canvas: Self) -> Result<Self> {
        let extent = |bytes| usize::try_from(word(bytes)).map_err(|_| malformed());
        let rect = Self {
            w: extent(bytes)?,
            h: extent(&bytes[4..])?,
            x: extent(&bytes[8..])?,
            y: extent(&bytes[12..])?,
        };
        if rect.w == 0
            || rect.h == 0
            || rect.x.checked_add(rect.w).is_none_or(|end| end > canvas.w)
            || rect.y.checked_add(rect.h).is_none_or(|end| end > canvas.h)
        {
            return Err(malformed());
        }
        Ok(rect)
    }

    fn rows(self, stride: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        (self.y..self.y + self.h).map(move |y| {
            let start = y * stride + self.x;
            start..start + self.w
        })
    }

    fn pixels(self) -> usize {
        self.w * self.h
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Disposal {
    #[default]
    None,
    Background,
    Previous,
}

#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    rect: Rect,
    disposal: Disposal,
    over: bool,
    // Byte offsets of the first and last data chunk, spanning any intervening ancillary chunks.
    start: usize,
    end: usize,
    payload: usize,
}

impl Frame {
    fn control(body: &[u8], canvas: Rect, first: bool) -> Result<Self> {
        let rect = Rect::parse(&body[4..], canvas)?;
        let disposal = match body[24] {
            0 => Disposal::None,
            1 => Disposal::Background,
            2 if first => Disposal::Background,
            2 => Disposal::Previous,
            _ => return Err(unsupported()),
        };
        if body[25] >= 2 {
            return Err(unsupported());
        }
        Ok(Self {
            rect,
            disposal,
            over: body[25] == 1,
            ..Self::default()
        })
    }

    fn add_data(&mut self, start: usize, end: usize, len: usize) -> Result<()> {
        self.payload += len;
        limit(
            self.payload,
            MAX_SAMPLE,
            "video: frame exceeds 4194304 encoded bytes",
        )?;
        if self.end == 0 {
            self.start = start;
        }
        self.end = end;
        Ok(())
    }
}

#[derive(Debug)]
pub struct Apng<'a> {
    pub(super) encoded_bytes: usize,
    pub(crate) bytes: &'a [u8],
    canvas: Rect,
    format: raster::Format<'a>,
    frames: [Frame; MAX_FRAMES],
    count: usize,
    idat_frame: bool,
    saved_pixels: usize,
}

fn check_sequence(body: &[u8], seq: &mut u32) -> Result<()> {
    if body.len() < 4 || word(body) != *seq {
        return Err(malformed());
    }
    *seq = seq.checked_add(1).ok_or_else(malformed)?;
    Ok(())
}

pub(super) fn parse(bytes: &[u8], encoded_bytes: usize) -> Result<Apng<'_>> {
    let mut rest = bytes.strip_prefix(PNG_SIGNATURE).ok_or_else(malformed)?;
    let (kind, header) = chunk(&mut rest).ok_or_else(malformed)?;
    if kind == b"CgBI" {
        return Err(unsupported());
    }
    if kind != b"IHDR" || header.len() != 13 {
        return Err(malformed());
    }
    let canvas = Rect {
        w: word(header) as usize,
        h: word(&header[4..]) as usize,
        ..Rect::default()
    };
    if canvas.w == 0 || canvas.h == 0 {
        return Err(malformed());
    }
    let dimensions_error = "video: frame dimensions exceed limit";
    limit(canvas.w.max(canvas.h), MAX_EDGE, dimensions_error)?;
    limit(canvas.pixels(), MAX_FRAME_PIXELS, dimensions_error)?;
    let mut apng = Apng {
        encoded_bytes,
        bytes,
        canvas,
        format: raster::Format::parse(header)?,
        frames: [Frame::default(); MAX_FRAMES],
        count: 0,
        idat_frame: false,
        saved_pixels: 0,
    };

    let wrong_container = || Error::Unsupported(UNSUPPORTED_FORMAT_ERROR.into());
    let (mut declared, mut seq) = (None, 0);
    let (mut idat_started, mut idat_closed) = (false, false);
    for _ in 1..MAX_APNG_CHUNKS {
        let start = bytes.len() - rest.len();
        let (kind, body) = chunk(&mut rest).ok_or_else(malformed)?;
        let end = bytes.len() - rest.len();
        idat_closed |= idat_started && kind != b"IDAT";
        match kind {
            b"IHDR" => return Err(malformed()),
            b"PLTE" if !idat_started => apng.format.set_palette(body)?,
            b"tRNS" if !idat_started => apng.format.set_transparency(body)?,
            b"acTL" if !idat_started && declared.is_none() && body.len() == 8 => {
                let count = word(body) as usize;
                if count == 0 {
                    return Err(malformed());
                }
                limit(count, MAX_FRAMES, "video: frame count exceeds 32")?;
                limit(
                    canvas.pixels() * count,
                    MAX_TOTAL_PIXELS,
                    "video: total pixels exceed 8388608",
                )?;
                declared = Some(count);
            }
            b"acTL" | b"PLTE" | b"tRNS" => return Err(malformed()),
            b"fcTL" => {
                let count = declared.ok_or_else(malformed)?;
                if body.len() != 26
                    || apng.count >= count
                    || (apng.count > 0 && apng.frames[apng.count - 1].end == 0)
                {
                    return Err(malformed());
                }
                check_sequence(body, &mut seq)?;
                let index = apng.count;
                let frame = Frame::control(body, canvas, index == 0)?;
                if !idat_started {
                    if index != 0 || frame.rect != canvas {
                        return Err(malformed());
                    }
                    apng.idat_frame = true;
                }
                if index + 1 < count && frame.disposal == Disposal::Previous {
                    apng.saved_pixels = apng.saved_pixels.max(frame.rect.pixels());
                }
                apng.frames[index] = frame;
                apng.count += 1;
            }
            b"IDAT" => {
                if idat_closed {
                    return Err(malformed());
                }
                apng.format.check_palette()?;
                idat_started = true;
                if apng.idat_frame {
                    apng.frames[0].add_data(start, end, body.len())?;
                }
            }
            b"fdAT" => {
                if !idat_started || apng.count <= usize::from(apng.idat_frame) {
                    return Err(malformed());
                }
                check_sequence(body, &mut seq)?;
                apng.frames[apng.count - 1].add_data(start, end, body.len() - 4)?;
            }
            b"IEND" => {
                if !body.is_empty() || !rest.is_empty() || !idat_started {
                    return Err(malformed());
                }
                if declared.is_none() {
                    return Err(wrong_container());
                }
                if declared != Some(apng.count) || apng.frames[apng.count - 1].end == 0 {
                    return Err(malformed());
                }
                return Ok(apng);
            }
            _ if kind[0] & 0x20 == 0 => return Err(unsupported()),
            _ => {}
        }
    }
    if rest.is_empty() {
        return Err(malformed());
    }
    Err(Error::InvalidArgument(CHUNK_LIMIT_ERROR.into()))
}

/// Read the zlib stream directly from chunk payloads across arbitrary byte boundaries.
struct ChunkDataReader<'a> {
    chunks: &'a [u8],
    payload: &'a [u8],
    idat: bool,
}

impl Iterator for ChunkDataReader<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        loop {
            if let Some((&byte, tail)) = self.payload.split_first() {
                self.payload = tail;
                return Some(byte);
            }
            let (kind, body) = chunk(&mut self.chunks)?;
            match kind {
                b"IDAT" if self.idat => self.payload = body,
                b"fdAT" if !self.idat => self.payload = body.get(4..)?,
                _ => {}
            }
        }
    }
}

impl Apng<'_> {
    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.canvas.w as u32, self.canvas.h as u32)
    }

    pub(super) fn frame_count(&self) -> usize {
        self.count
    }

    pub(super) fn decode_retained(&self) -> usize {
        if self.count == 1 {
            0
        } else {
            4 * (self.canvas.pixels() + self.saved_pixels)
        }
    }

    pub(super) fn decode_peak(&self) -> usize {
        self.canvas.pixels() * if self.count == 1 { 7 } else { 3 }
    }

    fn data(&self, i: usize, frame: Frame) -> ChunkDataReader<'_> {
        ChunkDataReader {
            chunks: &self.bytes[frame.start..frame.end],
            payload: &[],
            idat: i == 0 && self.idat_frame,
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        let mut scratch = raster::Scratch::new();
        for (i, &frame) in self.frames[..self.count].iter().enumerate() {
            scratch.decode(
                &self.format,
                frame.rect,
                self.data(i, frame),
                |row, _, _, _, width| self.format.validate_row(row, width),
            )?;
        }
        Ok(())
    }

    pub(super) fn visit_frames(
        &self,
        mut visit: impl FnMut(usize, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let stride = self.canvas.w;
        let mut canvas = try_filled(self.canvas.pixels(), [0; 4])?;
        let mut saved = if self.saved_pixels == 0 {
            Vec::new()
        } else {
            try_filled(self.saved_pixels, [0; 4])?
        };
        let mut scratch = raster::Scratch::new();
        for (i, &frame) in self.frames[..self.count].iter().enumerate() {
            let last = i + 1 == self.count;
            if last {
                // Release the snapshot before allocating the last output.
                drop(std::mem::take(&mut saved));
            } else if frame.disposal == Disposal::Previous {
                for (range, row) in frame
                    .rect
                    .rows(stride)
                    .zip(saved.chunks_exact_mut(frame.rect.w))
                {
                    row.copy_from_slice(&canvas[range]);
                }
            }
            scratch.decode(
                &self.format,
                frame.rect,
                self.data(i, frame),
                |row, y, x, dx, width| {
                    for col in 0..width {
                        let pixel = self.format.pixel(row, col)?;
                        let dst = &mut canvas[y * stride + x + col * dx];
                        *dst = if frame.over {
                            src_over(pixel, *dst)
                        } else {
                            pixel
                        };
                    }
                    Ok(())
                },
            )?;
            let mut pixels = try_vec(self.canvas.pixels() * 3)?;
            for p in &canvas {
                pixels.extend_from_slice(&p[..3]);
            }
            let (width, height) = self.dimensions();
            let rgb = RgbImage {
                width,
                height,
                pixels,
            };
            if last {
                drop(canvas);
                return visit(i, rgb);
            }
            visit(i, rgb)?;
            match frame.disposal {
                Disposal::None => {}
                Disposal::Background => {
                    for range in frame.rect.rows(stride) {
                        canvas[range].fill([0; 4]);
                    }
                }
                Disposal::Previous => {
                    for (range, row) in frame
                        .rect
                        .rows(stride)
                        .zip(saved.chunks_exact(frame.rect.w))
                    {
                        canvas[range].copy_from_slice(row);
                    }
                }
            }
        }
        Ok(())
    }
}
