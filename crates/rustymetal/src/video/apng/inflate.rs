//! Streaming zlib framing and DEFLATE with fixed memory for APNG prevalidation and drawing.

use super::{Result, malformed_zlib, unsupported};
use crate::image::inflate::{CL_ORDER, DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA};

pub(super) const WINDOW: usize = 32_768;
const FAST_BITS: u32 = 9;
const FAST_LEN: usize = 1 << FAST_BITS;

struct Bits<I> {
    input: I,
    acc: u32,
    count: u32,
}

impl<I: Iterator<Item = u8>> Bits<I> {
    fn fill(&mut self, bits: u32) -> Result<()> {
        while self.count < bits {
            let byte = self.input.next().ok_or_else(malformed_zlib)?;
            self.acc |= u32::from(byte) << self.count;
            self.count += 8;
        }
        Ok(())
    }

    fn read(&mut self, bits: u32) -> Result<u32> {
        self.fill(bits)?;
        Ok(self.take(bits))
    }

    fn take(&mut self, bits: u32) -> u32 {
        let out = self.acc & ((1 << bits) - 1);
        self.acc >>= bits;
        self.count -= bits;
        out
    }

    fn align(&mut self) {
        self.take(self.count % 8);
    }
}

struct Huff {
    fast: [u16; FAST_LEN],
    counts: [u16; 16],
    symbols: [u16; 288],
}

impl Huff {
    /// An incomplete tree is legal only for a single one-bit lit/dist code, or when the distance
    /// alphabet is empty and the block emits no matches.
    const fn build(lengths: &[u8], allow_single: bool, allow_empty: bool) -> Option<Self> {
        let mut counts = [0; 16];
        let mut i = 0;
        while i < lengths.len() {
            counts[lengths[i] as usize] += 1;
            i += 1;
        }
        let used = lengths.len() - counts[0] as usize;
        counts[0] = 0;
        let mut left = 1i32;
        let mut offsets = [0; 16];
        let mut len = 1;
        while len < 16 {
            left = 2 * left - counts[len] as i32;
            if left < 0 {
                return None;
            }
            offsets[len] = offsets[len - 1] + counts[len - 1] as usize;
            len += 1;
        }
        if left != 0 && !(allow_single && used == 1 && counts[1] == 1 || allow_empty && used == 0) {
            return None;
        }

        let mut symbols = [0; 288];
        let mut sym = 0;
        while sym < lengths.len() {
            let len = lengths[sym] as usize;
            if len != 0 {
                symbols[offsets[len]] = sym as u16;
                offsets[len] += 1;
            }
            sym += 1;
        }

        let mut fast = [0; FAST_LEN];
        let (mut code, mut i, mut len) = (0u16, 0, 1);
        while len <= FAST_BITS {
            let end = i + counts[len as usize] as usize;
            while i < end {
                let mut index = (code.reverse_bits() >> (16 - len)) as usize;
                while index < FAST_LEN {
                    fast[index] = symbols[i] << 4 | len as u16;
                    index += 1 << len;
                }
                code += 1;
                i += 1;
            }
            code <<= 1;
            len += 1;
        }
        Some(Self {
            fast,
            counts,
            symbols,
        })
    }

    fn decode(&self, bits: &mut Bits<impl Iterator<Item = u8>>) -> Result<usize> {
        // zlib requires four trailer bytes, so a valid stream always has this much lookahead.
        bits.fill(FAST_BITS)?;
        let entry = self.fast[bits.acc as usize & (FAST_LEN - 1)];
        if entry != 0 {
            bits.take(u32::from(entry & 15));
            return Ok(usize::from(entry >> 4));
        }
        let (mut code, mut first, mut index) = (0, 0, 0);
        for &count in &self.counts[1..] {
            code = (code << 1) | bits.read(1)? as usize;
            let count = usize::from(count);
            if code < first + count {
                return Ok(usize::from(self.symbols[index + code - first]));
            }
            index += count;
            first = (first + count) << 1;
        }
        Err(malformed_zlib())
    }
}

static FIXED_LITERAL: Option<Huff> = {
    let mut lengths = [8; 288];
    let mut i = 144;
    while i < 256 {
        lengths[i] = 9;
        i += 1;
    }
    while i < 280 {
        lengths[i] = 7;
        i += 1;
    }
    Huff::build(&lengths, false, false)
};
static FIXED_DISTANCE: Option<Huff> = Huff::build(&[5; 32], false, false);

fn dynamic(bits: &mut Bits<impl Iterator<Item = u8>>) -> Result<(Huff, Huff)> {
    let lit_count = bits.read(5)? as usize + 257;
    let dist_count = bits.read(5)? as usize + 1;
    let code_count = bits.read(4)? as usize + 4;
    if lit_count > 286 {
        return Err(malformed_zlib());
    }
    let mut code_lengths = [0; 19];
    for &i in &CL_ORDER[..code_count] {
        code_lengths[i] = bits.read(3)? as u8;
    }
    let codes = Huff::build(&code_lengths, false, false).ok_or_else(malformed_zlib)?;
    let mut lengths = [0; 286 + 32];
    let lengths = &mut lengths[..lit_count + dist_count];
    let mut i = 0;
    while i < lengths.len() {
        let (len, repeat) = match codes.decode(bits)? {
            value @ 0..=15 => (value as u8, 1),
            16 if i != 0 => (lengths[i - 1], 3 + bits.read(2)? as usize),
            17 => (0, 3 + bits.read(3)? as usize),
            18 => (0, 11 + bits.read(7)? as usize),
            _ => return Err(malformed_zlib()),
        };
        lengths
            .get_mut(i..i + repeat)
            .ok_or_else(malformed_zlib)?
            .fill(len);
        i += repeat;
    }
    if lengths[256] == 0 {
        return Err(malformed_zlib());
    }
    let (lit, dist) = lengths.split_at(lit_count);
    Ok((
        Huff::build(lit, true, false).ok_or_else(malformed_zlib)?,
        Huff::build(dist, true, true).ok_or_else(malformed_zlib)?,
    ))
}

struct Output<'a, F> {
    window: &'a mut [u8; WINDOW],
    window_limit: usize,
    total: usize,
    emit: F,
}

impl<F: FnMut(u8) -> Result<()>> Output<'_, F> {
    fn push(&mut self, byte: u8) -> Result<()> {
        (self.emit)(byte)?;
        self.window[self.total % WINDOW] = byte;
        self.total += 1;
        Ok(())
    }

    fn copy(&mut self, distance: usize, len: usize) -> Result<()> {
        if distance > self.total || distance > self.window_limit {
            return Err(malformed_zlib());
        }
        for _ in 0..len {
            let byte = self.window[(self.total - distance) % WINDOW];
            self.push(byte)?;
        }
        Ok(())
    }

    fn block(
        &mut self,
        bits: &mut Bits<impl Iterator<Item = u8>>,
        lit: &Huff,
        dist: &Huff,
    ) -> Result<()> {
        loop {
            let sym = lit.decode(bits)?;
            match sym {
                0..=255 => self.push(sym as u8)?,
                256 => return Ok(()),
                257..=285 => {
                    let i = sym - 257;
                    let len =
                        usize::from(LEN_BASE[i]) + bits.read(u32::from(LEN_EXTRA[i]))? as usize;
                    let i = dist.decode(bits)?;
                    let base = DIST_BASE.get(i).ok_or_else(malformed_zlib)?;
                    let distance =
                        usize::from(*base) + bits.read(u32::from(DIST_EXTRA[i]))? as usize;
                    self.copy(distance, len)?;
                }
                _ => return Err(malformed_zlib()),
            }
        }
    }
}

pub(super) fn zlib(
    mut input: impl Iterator<Item = u8>,
    window: &mut [u8; WINDOW],
    emit: impl FnMut(u8) -> Result<()>,
) -> Result<()> {
    let cmf = input.next().ok_or_else(malformed_zlib)?;
    let flg = input.next().ok_or_else(malformed_zlib)?;
    let cinfo = cmf >> 4;
    if cmf & 15 != 8 || cinfo > 7 || !u16::from_be_bytes([cmf, flg]).is_multiple_of(31) {
        return Err(malformed_zlib());
    }
    if flg & 0x20 != 0 {
        return Err(unsupported());
    }
    let mut bits = Bits {
        input,
        acc: 0,
        count: 0,
    };
    let mut out = Output {
        window,
        window_limit: 1 << (cinfo + 8),
        total: 0,
        emit,
    };
    loop {
        let last = bits.read(1)? != 0;
        match bits.read(2)? {
            0 => {
                bits.align();
                let len = bits.read(16)? as u16;
                if bits.read(16)? as u16 != !len {
                    return Err(malformed_zlib());
                }
                for _ in 0..len {
                    out.push(bits.read(8)? as u8)?;
                }
            }
            1 => out.block(
                &mut bits,
                FIXED_LITERAL.as_ref().ok_or_else(malformed_zlib)?,
                FIXED_DISTANCE.as_ref().ok_or_else(malformed_zlib)?,
            )?,
            2 => {
                let (lit, dist) = dynamic(&mut bits)?;
                out.block(&mut bits, &lit, &dist)?;
            }
            _ => return Err(malformed_zlib()),
        }
        if last {
            bits.align();
            // The Adler-32 trailer is required; its value is not used.
            for _ in 0..4 {
                bits.read(8)?;
            }
            if bits.count != 0 || bits.input.next().is_some() {
                return Err(malformed_zlib());
            }
            return Ok(());
        }
    }
}
