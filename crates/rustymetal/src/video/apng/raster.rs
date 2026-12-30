//! Reconstruct APNG scanlines with one current row and one prior row.

use super::{
    ChunkDataReader, MAX_EDGE, Rect, Result, inflate, malformed, malformed_zlib, unsupported,
};
use crate::image::{ADAM7, paeth};

const MAX_ROW: usize = MAX_EDGE * 8; // RGBA16.

#[derive(Debug)]
enum Transparency<'a> {
    Opaque,
    Gray(u16),
    Rgb([u16; 3]),
    Palette(&'a [u8]),
}

#[derive(Debug)]
pub(super) struct Format<'a> {
    color: u8,
    depth: usize,
    channels: usize,
    interlaced: bool,
    palette: &'a [[u8; 3]],
    transparency: Transparency<'a>,
}

impl<'a> Format<'a> {
    pub(super) fn parse(header: &[u8]) -> Result<Self> {
        let color = header[9];
        let depth = usize::from(header[8]);
        let channels = match (color, depth) {
            (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) => 1,
            (2, 8 | 16) => 3,
            (4, 8 | 16) => 2,
            (6, 8 | 16) => 4,
            _ => return Err(unsupported()),
        };
        if header[10] != 0 || header[11] != 0 || header[12] > 1 {
            return Err(unsupported());
        }
        Ok(Self {
            color,
            depth,
            channels,
            interlaced: header[12] == 1,
            palette: &[],
            transparency: Transparency::Opaque,
        })
    }

    pub(super) fn set_palette(&mut self, body: &'a [u8]) -> Result<()> {
        let (palette, remainder) = body.as_chunks::<3>();
        if !self.palette.is_empty()
            || !matches!(self.transparency, Transparency::Opaque)
            || matches!(self.color, 0 | 4)
            || palette.is_empty()
            || !remainder.is_empty()
            || palette.len() > 256
            || (self.color == 3 && palette.len() > 1 << self.depth)
        {
            return Err(malformed());
        }
        self.palette = palette;
        Ok(())
    }

    pub(super) fn set_transparency(&mut self, body: &'a [u8]) -> Result<()> {
        if !matches!(self.transparency, Transparency::Opaque) {
            return Err(malformed());
        }
        self.transparency = match (self.color, body) {
            (0, &[hi, lo]) => Transparency::Gray(u16::from_be_bytes([hi, lo])),
            (2, &[a, b, c, d, e, f]) => Transparency::Rgb([
                u16::from_be_bytes([a, b]),
                u16::from_be_bytes([c, d]),
                u16::from_be_bytes([e, f]),
            ]),
            (3, alpha) if !alpha.is_empty() && alpha.len() <= self.palette.len() => {
                Transparency::Palette(alpha)
            }
            _ => return Err(malformed()),
        };
        Ok(())
    }

    pub(super) fn check_palette(&self) -> Result<()> {
        if self.color == 3 && self.palette.is_empty() {
            return Err(malformed());
        }
        Ok(())
    }

    fn sample(&self, row: &[u8], i: usize) -> u16 {
        match self.depth {
            16 => u16::from_be_bytes([row[i * 2], row[i * 2 + 1]]),
            8 => u16::from(row[i]),
            depth => {
                let bit = i * depth;
                u16::from((row[bit / 8] >> (8 - depth - bit % 8)) & ((1 << depth) - 1))
            }
        }
    }

    pub(super) fn validate_row(&self, row: &[u8], width: usize) -> Result<()> {
        if self.color == 3 {
            for i in 0..width {
                if usize::from(self.sample(row, i)) >= self.palette.len() {
                    return Err(malformed_zlib());
                }
            }
        }
        Ok(())
    }

    pub(super) fn pixel(&self, row: &[u8], x: usize) -> Result<[u8; 4]> {
        let sample = |c| self.sample(row, x * self.channels + c);
        let to8 = |value: u16| match self.depth {
            16 => (value >> 8) as u8,
            8 => value as u8,
            n => (value * (255 / ((1 << n) - 1))) as u8,
        };
        Ok(match self.color {
            0 | 4 => {
                let raw = sample(0);
                let gray = to8(raw);
                let alpha = if self.color == 4 {
                    to8(sample(1))
                } else if matches!(self.transparency, Transparency::Gray(key) if key == raw) {
                    0
                } else {
                    255
                };
                [gray, gray, gray, alpha]
            }
            3 => {
                let i = usize::from(sample(0));
                let &[r, g, b] = self.palette.get(i).ok_or_else(malformed_zlib)?;
                let alpha = match self.transparency {
                    Transparency::Palette(alpha) => alpha.get(i).copied().unwrap_or(255),
                    _ => 255,
                };
                [r, g, b, alpha]
            }
            _ => {
                let raw = [sample(0), sample(1), sample(2)];
                let [r, g, b] = raw.map(to8);
                let alpha = if self.color == 6 {
                    to8(sample(3))
                } else if matches!(self.transparency, Transparency::Rgb(key) if key == raw) {
                    0
                } else {
                    255
                };
                [r, g, b, alpha]
            }
        })
    }
}

struct Pass {
    x: usize,
    y: usize,
    dx: usize,
    dy: usize,
    width: usize,
    height: usize,
    row_bytes: usize,
}

fn passes(format: &Format<'_>, rect: Rect) -> impl Iterator<Item = Pass> {
    let steps: &[_] = if format.interlaced {
        &ADAM7
    } else {
        &[(0, 0, 1, 1)]
    };
    let bits = format.depth * format.channels;
    steps.iter().filter_map(move |&(x, y, dx, dy)| {
        let width = rect.w.saturating_sub(x).div_ceil(dx);
        let height = rect.h.saturating_sub(y).div_ceil(dy);
        (width != 0 && height != 0).then_some(Pass {
            x: rect.x + x,
            y: rect.y + y,
            dx,
            dy,
            width,
            height,
            row_bytes: (width * bits).div_ceil(8),
        })
    })
}

pub(super) struct Scratch {
    window: [u8; inflate::WINDOW],
    rows: [[u8; MAX_ROW]; 2],
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            window: [0; inflate::WINDOW],
            rows: [[0; MAX_ROW]; 2],
        }
    }

    pub(super) fn decode(
        &mut self,
        format: &Format<'_>,
        rect: Rect,
        input: ChunkDataReader<'_>,
        mut row_ready: impl FnMut(&[u8], usize, usize, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let bpp = (format.depth * format.channels).div_ceil(8);
        let mut passes = passes(format, rect);
        let mut pass = passes.next();
        let (mut y, mut pos, mut filter) = (0, 0, 0);
        let [mut current, mut prior] = self.rows.each_mut();

        inflate::zlib(input, &mut self.window, |byte| {
            let p = pass.as_ref().ok_or_else(malformed_zlib)?;
            if pos == 0 {
                filter = byte;
                if filter > 4 {
                    return Err(malformed_zlib());
                }
            } else {
                let i = pos - 1;
                let a = if i >= bpp { current[i - bpp] } else { 0 };
                let b = if y != 0 { prior[i] } else { 0 };
                let c = if y != 0 && i >= bpp {
                    prior[i - bpp]
                } else {
                    0
                };
                let prediction = match filter {
                    1 => a,
                    2 => b,
                    3 => u16::midpoint(u16::from(a), u16::from(b)) as u8,
                    4 => paeth(a, b, c),
                    _ => 0,
                };
                current[i] = byte.wrapping_add(prediction);
            }
            if pos == p.row_bytes {
                row_ready(&current[..p.row_bytes], p.y + y * p.dy, p.x, p.dx, p.width)?;
                std::mem::swap(&mut current, &mut prior);
                pos = 0;
                y += 1;
                if y == p.height {
                    pass = passes.next();
                    y = 0;
                }
            } else {
                pos += 1;
            }
            Ok(())
        })?;
        if pass.is_some() {
            return Err(malformed_zlib());
        }
        Ok(())
    }
}
