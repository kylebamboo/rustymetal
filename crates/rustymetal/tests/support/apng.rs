//! Small PNG/APNG fixtures shared by the parser, CLI, and HTTP tests.
#![allow(dead_code)] // Each test target uses a different subset of these builders.

pub(crate) fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&(data.len() as u32).to_be_bytes());
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    png.extend_from_slice(&[0; 4]); // Decoders check CRC framing.
}

pub(crate) fn header(w: u32, h: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([depth, color, 0, 0, interlace]);
    chunk(&mut png, b"IHDR", &ihdr);
    png
}

pub(crate) fn animation(png: &mut Vec<u8>, count: u32) {
    chunk(png, b"acTL", &[count.to_be_bytes(), [0; 4]].concat());
}

pub(crate) fn control(png: &mut Vec<u8>, seq: &mut u32, rect: [u32; 4], dispose: u8, blend: u8) {
    let mut body = Vec::new();
    body.extend(seq.to_be_bytes());
    *seq += 1;
    for value in rect {
        body.extend(value.to_be_bytes());
    }
    body.extend([0, 1, 0, 1, dispose, blend]);
    chunk(png, b"fcTL", &body);
}

pub(crate) fn frame_data(png: &mut Vec<u8>, seq: &mut u32, compressed: &[u8]) {
    let mut body = seq.to_be_bytes().to_vec();
    *seq += 1;
    body.extend_from_slice(compressed);
    chunk(png, b"fdAT", &body);
}

pub(crate) fn stored(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut blocks = bytes.chunks(u16::MAX as usize).peekable();
    while let Some(block) = blocks.next() {
        let len = block.len() as u16;
        out.push(u8::from(blocks.peek().is_none()));
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    out.extend([0; 4]); // Adler-32 value is ignored.
    out
}

struct BitWriter {
    bytes: Vec<u8>,
    bits: u32,
    fill: u32,
}

impl BitWriter {
    fn put(&mut self, value: u32, count: u32) {
        self.bits |= value << self.fill;
        self.fill += count;
        while self.fill >= 8 {
            self.bytes.push(self.bits as u8);
            self.bits >>= 8;
            self.fill -= 8;
        }
    }

    fn code(&mut self, value: u32, count: u32) {
        self.put(value.reverse_bits() >> (32 - count), count);
    }
}

/// A fixed DEFLATE block with a literal zero and distance-one runs.
pub(crate) fn zeroes(mut len: usize) -> Vec<u8> {
    assert!(len > 0);
    let mut writer = BitWriter {
        bytes: vec![0x78, 0x01],
        bits: 0,
        fill: 0,
    };
    writer.put(3, 3);
    writer.code(0x30, 8);
    len -= 1;
    while len >= 258 {
        writer.code(0xc5, 8); // Length 258.
        writer.code(0, 5); // Distance 1.
        len -= 258;
    }
    // A short stored block would require a second header. Use fixed literals for the tail.
    for _ in 0..len {
        writer.code(0x30, 8);
    }
    writer.code(0, 7); // End of block.
    writer.put(0, (8 - writer.fill) % 8);
    writer.bytes.extend([0; 4]);
    writer.bytes
}

pub(crate) const RED: [u8; 3] = [225, 30, 40];
pub(crate) const GREEN: [u8; 3] = [20, 230, 50];
pub(crate) const BLUE: [u8; 3] = [30, 10, 240];

fn rgb_scanlines(w: usize, pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in pixels.chunks_exact(w) {
        raw.push(0);
        raw.extend_from_slice(row.as_flattened());
    }
    raw
}

pub(crate) fn rgb_png(w: u32, h: u32, pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut png = header(w, h, 8, 2, 0);
    chunk(
        &mut png,
        b"IDAT",
        &stored(&rgb_scanlines(w as usize, pixels)),
    );
    chunk(&mut png, b"IEND", &[]);
    png
}

/// Case 2. IDAT is red and the first animation frame is green throughout.
/// Frame 1 replaces one green pixel with blue.
pub(crate) fn fallback_apng(count: u32) -> Vec<u8> {
    assert!(matches!(count, 1 | 2));
    let mut png = header(3, 2, 8, 2, 0);
    animation(&mut png, count);
    chunk(&mut png, b"IDAT", &stored(&rgb_scanlines(3, &[RED; 6])));
    let mut seq = 0;
    control(&mut png, &mut seq, [3, 2, 0, 0], 0, 0);
    frame_data(&mut png, &mut seq, &stored(&rgb_scanlines(3, &[GREEN; 6])));
    if count == 2 {
        control(&mut png, &mut seq, [1, 1, 1, 0], 0, 0);
        frame_data(&mut png, &mut seq, &stored(&rgb_scanlines(1, &[BLUE])));
    }
    chunk(&mut png, b"IEND", &[]);
    png
}
