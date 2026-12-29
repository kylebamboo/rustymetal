//! Strict GIF87a/89a animation parsing and RGB8 compositing for encoded video.

use super::*;
use crate::image::{try_filled, try_vec};

const MAX_GIF_BLOCKS: usize = 1024;
const MAX_GIF_SUBBLOCKS: usize = 131_072;
const CODE_SPACE: usize = 4096;
const FRAME_SIZE_ERROR: &str = "video: frame exceeds 4194304 encoded bytes";

fn malformed() -> Error {
    Error::Format("video: malformed GIF container".into())
}

fn malformed_lzw() -> Error {
    Error::Format("video: malformed GIF LZW stream".into())
}

fn unsupported() -> Error {
    Error::Unsupported("video: unsupported GIF feature".into())
}

fn table_bytes(packed: u8) -> usize {
    if packed & 0x80 == 0 {
        return 0;
    }
    3 * (2 << (packed & 7))
}

/// Walk framed blocks until a second image tag is reachable. Stop at any truncated
/// framing or trailer; once the second tag is read, its contents do not affect routing.
pub(crate) fn is_animated_gif(mut bytes: impl Iterator<Item = u8>) -> bool {
    fn skip(bytes: &mut impl Iterator<Item = u8>, count: usize) -> Option<()> {
        if count > 0 {
            bytes.nth(count - 1)?;
        }
        Some(())
    }

    fn subblocks(bytes: &mut impl Iterator<Item = u8>) -> Option<()> {
        loop {
            let size = bytes.next()?;
            if size == 0 {
                return Some(());
            }
            skip(bytes, usize::from(size))?;
        }
    }

    fn probe(bytes: &mut impl Iterator<Item = u8>) -> Option<bool> {
        let mut header = [0; 6];
        for byte in &mut header {
            *byte = bytes.next()?;
        }
        if !matches!(&header, b"GIF87a" | b"GIF89a") {
            return Some(false);
        }
        let packed = bytes.nth(4)?;
        skip(bytes, 2 + table_bytes(packed))?;
        let mut have_image = false;
        loop {
            match bytes.next()? {
                0x2c if have_image => return Some(true),
                0x2c => {
                    have_image = true;
                    let packed = bytes.nth(8)?;
                    skip(bytes, table_bytes(packed) + 1)?; // Local table and minimum code size.
                    subblocks(bytes)?;
                }
                0x21 => {
                    bytes.next()?; // Extension label. Its size-prefixed fields are skippable.
                    subblocks(bytes)?;
                }
                _ => return Some(false),
            }
        }
    }

    probe(&mut bytes).unwrap_or(false)
}

#[derive(Clone, Copy, Debug, Default)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn pixels(self) -> usize {
        self.w * self.h
    }

    fn rows(self, stride: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        (self.y..self.y + self.h).map(move |y| {
            let start = 3 * (y * stride + self.x);
            start..start + self.w * 3
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Control {
    disposal: u8,
    transparent: Option<u8>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Frame<'a> {
    rect: Rect,
    palette: &'a [[u8; 3]],
    interlaced: bool,
    control: Control,
    min_code: u8,
    data: &'a [u8],
}

#[derive(Debug)]
pub struct Gif<'a> {
    pub(super) encoded_bytes: usize,
    pub(crate) bytes: &'a [u8],
    w: usize,
    h: usize,
    bg: [u8; 3],
    frames: [Frame<'a>; MAX_FRAMES],
    count: usize,
    saved_bytes: usize,
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = rest.split_at_checked(n).ok_or_else(malformed)?;
    *rest = tail;
    Ok(head)
}

fn palette<'a>(rest: &mut &'a [u8], packed: u8) -> Result<&'a [[u8; 3]]> {
    Ok(take(rest, table_bytes(packed))?.as_chunks::<3>().0)
}

fn word(bytes: &[u8], pos: usize) -> usize {
    usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]))
}

fn control(rest: &mut &[u8], is_89a: bool) -> Result<Control> {
    if !is_89a {
        return Err(unsupported());
    }
    let block = take(rest, 6)?;
    let packed = block[1];
    if block[0] != 4 || block[5] != 0 || packed & 0xe0 != 0 {
        return Err(malformed());
    }
    let disposal = (packed >> 2) & 7;
    if disposal > 3 || packed & 2 != 0 {
        return Err(unsupported());
    }
    Ok(Control {
        disposal,
        transparent: (packed & 1 != 0).then_some(block[4]),
    })
}

fn subblocks<'a>(
    rest: &mut &'a [u8],
    subblock_count: &mut usize,
    image_data: bool,
) -> Result<&'a [u8]> {
    let start = *rest;
    let mut payload = 0;
    loop {
        let size = usize::from(take(rest, 1)?[0]);
        if size == 0 {
            return Ok(&start[..start.len() - rest.len()]);
        }
        *subblock_count += 1;
        limit(
            *subblock_count,
            MAX_GIF_SUBBLOCKS,
            "video: GIF sub-block count exceeds 131072",
        )?;
        payload += size;
        if image_data {
            limit(payload, MAX_SAMPLE, FRAME_SIZE_ERROR)?;
        }
        take(rest, size)?;
    }
}

fn frame<'a>(
    rest: &mut &'a [u8],
    gif: &Gif<'_>,
    global: &'a [[u8; 3]],
    control: Control,
    subblock_count: &mut usize,
) -> Result<Frame<'a>> {
    let descriptor = take(rest, 9)?;
    let rect = Rect {
        x: word(descriptor, 0),
        y: word(descriptor, 2),
        w: word(descriptor, 4),
        h: word(descriptor, 6),
    };
    let packed = descriptor[8];
    if rect.w == 0
        || rect.h == 0
        || rect.x + rect.w > gif.w
        || rect.y + rect.h > gif.h
        || packed & 0x18 != 0
    {
        return Err(malformed());
    }
    let local = palette(rest, packed)?;
    let palette = if local.is_empty() { global } else { local };
    if palette.is_empty() {
        return Err(malformed());
    }
    let min_code = take(rest, 1)?[0];
    if !(2..=8).contains(&min_code) {
        return Err(malformed_lzw());
    }
    Ok(Frame {
        rect,
        palette,
        interlaced: packed & 0x40 != 0,
        control,
        min_code,
        data: subblocks(rest, subblock_count, true)?,
    })
}

pub(super) fn parse(bytes: &[u8], encoded_bytes: usize) -> Result<Gif<'_>> {
    // The caller has matched the version signature.
    let mut rest = &bytes[6..];
    let screen = take(&mut rest, 7)?;
    let w = word(screen, 0);
    let h = word(screen, 2);
    if w == 0 || h == 0 {
        return Err(malformed());
    }
    let dimensions_error = "video: frame dimensions exceed limit";
    limit(w.max(h), MAX_EDGE, dimensions_error)?;
    limit(w * h, MAX_FRAME_PIXELS, dimensions_error)?;
    let global = palette(&mut rest, screen[4])?;
    let bg = if global.is_empty() {
        [0; 3]
    } else {
        *global.get(usize::from(screen[5])).ok_or_else(malformed)?
    };
    let mut gif = Gif {
        encoded_bytes,
        bytes,
        w,
        h,
        bg,
        frames: [Frame::default(); MAX_FRAMES],
        count: 0,
        saved_bytes: 0,
    };
    let mut pending = None;
    let mut blocks = 0;
    let mut subblock_count = 0;
    loop {
        let tag = take(&mut rest, 1)?[0];
        if tag == 0x3b {
            if !rest.is_empty() || gif.count == 0 || pending.is_some() {
                return Err(malformed());
            }
            return Ok(gif);
        }
        blocks += 1;
        limit(
            blocks,
            MAX_GIF_BLOCKS,
            "video: GIF block count exceeds 1024",
        )?;
        match tag {
            0x21 => match take(&mut rest, 1)?[0] {
                0xf9 => {
                    if pending.is_some() {
                        return Err(malformed());
                    }
                    pending = Some(control(&mut rest, bytes.starts_with(b"GIF89a"))?);
                }
                0xff => {
                    if take(&mut rest, 1)?[0] != 11 {
                        return Err(malformed());
                    }
                    take(&mut rest, 11)?;
                    subblocks(&mut rest, &mut subblock_count, false)?;
                }
                0xfe => {
                    subblocks(&mut rest, &mut subblock_count, false)?;
                }
                _ => return Err(unsupported()),
            },
            0x2c => {
                limit(gif.count + 1, MAX_FRAMES, "video: frame count exceeds 32")?;
                limit(
                    w * h * (gif.count + 1),
                    MAX_TOTAL_PIXELS,
                    "video: total pixels exceed 8388608",
                )?;
                let frame = frame(
                    &mut rest,
                    &gif,
                    global,
                    pending.take().unwrap_or_default(),
                    &mut subblock_count,
                )?;
                if frame.control.disposal == 3 {
                    gif.saved_bytes = gif.saved_bytes.max(frame.rect.pixels() * 3);
                }
                gif.frames[gif.count] = frame;
                gif.count += 1;
            }
            _ => return Err(malformed()),
        }
    }
}

/// Reads LSB-first codes across sub-block boundaries without copying the data.
struct SubBlockReader<'a> {
    rest: &'a [u8],
    block: &'a [u8],
    bits: u32,
    available: u8,
}

impl<'a> SubBlockReader<'a> {
    fn new(rest: &'a [u8]) -> Self {
        Self {
            rest,
            block: &[],
            bits: 0,
            available: 0,
        }
    }

    fn byte(&mut self) -> Option<u8> {
        if self.block.is_empty() {
            let (&size, rest) = self.rest.split_first()?;
            if size == 0 {
                return None;
            }
            (self.block, self.rest) = rest.split_at_checked(usize::from(size))?;
        }
        let (&byte, block) = self.block.split_first()?;
        self.block = block;
        Some(byte)
    }

    fn code(&mut self, width: u8) -> Result<usize> {
        while self.available < width {
            let byte = self.byte().ok_or_else(malformed_lzw)?;
            self.bits |= u32::from(byte) << self.available;
            self.available += 8;
        }
        let code = self.bits & ((1 << width) - 1);
        self.bits >>= width;
        self.available -= width;
        Ok(code as usize)
    }

    fn at_end(&self) -> bool {
        self.block.is_empty() && self.rest == [0]
    }
}

impl Frame<'_> {
    fn visit_indices(&self, mut emit: impl FnMut(usize, u8)) -> Result<()> {
        // 16 KiB total. Only dictionary slots below next_code belong to the current epoch.
        let mut prefixes = [0u16; CODE_SPACE];
        let mut suffixes = [0u8; CODE_SPACE];
        let mut stack = [0u8; CODE_SPACE];
        let mut reader = SubBlockReader::new(self.data);
        let clear = 1 << self.min_code;
        let eoi = clear + 1;
        let mut next_code = eoi + 1;
        let mut width = self.min_code + 1;
        let mut previous = None;
        let mut written = 0;
        let pixels = self.rect.pixels();
        loop {
            let code = reader.code(width)?;
            if code == eoi {
                return if written == pixels && reader.at_end() {
                    Ok(())
                } else {
                    Err(malformed_lzw())
                };
            }
            if written == pixels {
                return Err(malformed_lzw());
            }
            if code == clear {
                next_code = eoi + 1;
                width = self.min_code + 1;
                previous = None;
                continue;
            }
            let mut len = 0;
            let mut head = code;
            if let Some(prev) = previous {
                if code > next_code {
                    return Err(malformed_lzw());
                }
                let kwkwk = code == next_code;
                if kwkwk {
                    head = prev;
                    len = 1; // The final symbol is the first symbol of the previous string.
                }
                // Each stored prefix is strictly smaller than its code. The longest
                // possible chain, including one extra symbol for KwKwK, fits in stack.
                while head >= clear {
                    stack[len] = suffixes[head];
                    len += 1;
                    head = usize::from(prefixes[head]);
                }
                if kwkwk {
                    stack[0] = head as u8;
                }
                if next_code < CODE_SPACE {
                    prefixes[next_code] = prev as u16;
                    suffixes[next_code] = head as u8;
                    next_code += 1;
                    if next_code == 1 << width && next_code < CODE_SPACE {
                        width += 1;
                    }
                }
            } else if code >= clear {
                return Err(malformed_lzw());
            }
            stack[len] = head as u8;
            if len + 1 > pixels - written {
                return Err(malformed_lzw());
            }
            for &index in stack[..=len].iter().rev() {
                if Some(index) != self.control.transparent
                    && usize::from(index) >= self.palette.len()
                {
                    return Err(malformed_lzw());
                }
                emit(written, index);
                written += 1;
            }
            previous = Some(code);
        }
    }

    fn draw(&self, canvas: &mut [u8], stride: usize) -> Result<()> {
        let mut start = 0;
        self.visit_indices(|offset, index| {
            let col = offset % self.rect.w;
            if col == 0 {
                let row = offset / self.rect.w;
                let y = if self.interlaced {
                    interlace_row(row, self.rect.h)
                } else {
                    row
                };
                start = 3 * ((self.rect.y + y) * stride + self.rect.x);
            }
            if self.control.transparent != Some(index) {
                let at = start + col * 3;
                canvas[at..at + 3].copy_from_slice(&self.palette[usize::from(index)]);
            }
        })
    }
}

fn interlace_row(mut row: usize, h: usize) -> usize {
    for (start, step) in [(0, 8), (4, 8), (2, 4)] {
        let rows = h.saturating_sub(start).div_ceil(step);
        if row < rows {
            return start + row * step;
        }
        row -= rows;
    }
    1 + row * 2
}

fn fill_rgb(bytes: &mut [u8], rgb: [u8; 3]) {
    for pixel in bytes.as_chunks_mut::<3>().0 {
        *pixel = rgb;
    }
}

impl Gif<'_> {
    fn frames(&self) -> &[Frame<'_>] {
        &self.frames[..self.count]
    }

    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.w as u32, self.h as u32)
    }

    pub(super) fn frame_count(&self) -> usize {
        self.count
    }

    fn canvas_bytes(&self) -> usize {
        self.w * self.h * 3
    }

    pub(super) fn decode_retained(&self) -> usize {
        if self.count == 1 {
            0
        } else {
            self.canvas_bytes() + self.saved_bytes
        }
    }

    pub(super) fn decode_peak(&self) -> usize {
        // A single frame moves the original canvas into the visitor. Its snapshot
        // is charged here and released before preprocessing. Otherwise the retained
        // canvas and snapshot stay live while the visitor owns the cloned output.
        self.canvas_bytes() + if self.count == 1 { self.saved_bytes } else { 0 }
    }

    pub(super) fn validate(&self) -> Result<()> {
        for frame in self.frames() {
            frame.visit_indices(|_, _| ())?;
        }
        Ok(())
    }

    pub(super) fn visit_frames(
        &self,
        mut visit: impl FnMut(usize, RgbImage) -> Result<()>,
    ) -> Result<()> {
        let mut canvas = try_filled(self.canvas_bytes(), 0)?;
        fill_rgb(&mut canvas, self.bg);
        let mut saved = if self.saved_bytes == 0 {
            Vec::new()
        } else {
            try_filled(self.saved_bytes, 0)?
        };
        let (width, height) = self.dimensions();
        let image = |pixels| RgbImage {
            width,
            height,
            pixels,
        };
        for (i, frame) in self.frames().iter().enumerate() {
            let row_bytes = 3 * frame.rect.w;
            if frame.control.disposal == 3 {
                for (row, dst) in frame
                    .rect
                    .rows(self.w)
                    .zip(saved.chunks_exact_mut(row_bytes))
                {
                    dst.copy_from_slice(&canvas[row]);
                }
            }
            frame.draw(&mut canvas, self.w)?;
            if i + 1 == self.count {
                drop(saved);
                return visit(i, image(canvas));
            }
            let mut output = try_vec(canvas.len())?;
            output.extend_from_slice(&canvas);
            visit(i, image(output))?;
            match frame.control.disposal {
                2 => {
                    for row in frame.rect.rows(self.w) {
                        fill_rgb(&mut canvas[row], self.bg);
                    }
                }
                3 => {
                    for (row, src) in frame.rect.rows(self.w).zip(saved.chunks_exact(row_bytes)) {
                        canvas[row].copy_from_slice(src);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}
