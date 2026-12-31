//! SHA-256 (FIPS 180-4): one-shot and streaming (`Sha256`) hashing with 1 MiB file reads.

use crate::{Error, Result};
use std::io::{ErrorKind, Read};
use std::path::Path;

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming file read chunk size (1 MiB) so multi-GB model files are never buffered in RAM.
pub const STREAM_CHUNK_BYTES: usize = 1 << 20;

fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(*c);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
        *x = x.wrapping_add(y);
    }
}

/// Streaming SHA-256 (FIPS 180-4) hasher.
#[derive(Clone, Debug)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 { h: IV, buf: [0u8; 64], buf_len: 0, total_bytes: 0 }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                compress(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        for block in chunks {
            compress(&mut self.h, block);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn update_u32_le(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    /// Hash a slice of `f32` values as packed little-endian IEEE-754 `u32` bit patterns.
    pub fn update_f32_le_slice(&mut self, values: &[f32]) {
        const CHUNK_FLOATS: usize = 1024;
        let mut buf = [0u8; CHUNK_FLOATS * 4];
        for chunk in values.chunks(CHUNK_FLOATS) {
            for (dst, &v) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = v.to_bits().to_le_bytes();
            }
            self.update(&buf[..chunk.len() * 4]);
        }
    }

    pub fn update_u64_le(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    /// Feed `data` preceded by its `u64` little-endian byte length (unambiguous framing).
    pub fn update_len_prefixed(&mut self, data: &[u8]) {
        self.update_u64_le(data.len() as u64);
        self.update(data);
    }

    /// Stream `reader` in 1 MiB chunks, returning the number of bytes hashed.
    pub fn update_reader(&mut self, reader: &mut impl Read) -> std::io::Result<u64> {
        let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
        let mut total = 0u64;
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => return Ok(total),
                Ok(n) => {
                    self.update(&chunk[..n]);
                    total = total.wrapping_add(n as u64);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Stream a file from disk in 1 MiB chunks, returning the number of bytes hashed.
    pub fn update_file(&mut self, path: &Path) -> Result<u64> {
        let mut file = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        self.update_reader(&mut file).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            compress(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&(self.total_bytes.wrapping_mul(8)).to_be_bytes());
        compress(&mut self.h, &self.buf);
        let mut out = [0u8; 32];
        for (o, x) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.h) {
            *o = x.to_be_bytes();
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        format_hex(&self.finalize())
    }
}

/// Format a 32-byte digest as 64 lowercase hexadecimal characters.
pub fn format_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lower-case hex of `sha256(data)`.
pub fn sha256_hex(data: &[u8]) -> String {
    format_hex(&sha256(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_digests() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        // two blocks
        assert_eq!(sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sha256_hex(&[b'a'; 1000]), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    }

    #[test]
    fn streaming_matches_one_shot_across_chunk_and_block_boundaries() {
        let payloads: Vec<Vec<u8>> = vec![
            vec![],
            b"abc".to_vec(),
            vec![0x5a; 55],
            vec![0x5a; 56],
            vec![0x5a; 57],
            vec![0x5a; 63],
            vec![0x5a; 64],
            vec![0x5a; 65],
            (0..2048).map(|i| (i * 37 % 251) as u8).collect(),
        ];
        for payload in &payloads {
            let want = sha256(payload);
            for step in [1usize, 3, 7, 13, 55, 56, 63, 64, 65, 129, 512] {
                let mut h = Sha256::new();
                for chunk in payload.chunks(step) {
                    h.update(chunk);
                }
                assert_eq!(h.finalize(), want, "len={} step={step}", payload.len());
            }
        }
        // Multi-MiB streaming reader (> STREAM_CHUNK_BYTES)
        let big: Vec<u8> = (0..(2 * STREAM_CHUNK_BYTES + 12345)).map(|i| (i.wrapping_mul(131) & 0xff) as u8).collect();
        let mut h = Sha256::new();
        let mut cursor = std::io::Cursor::new(&big);
        let n = h.update_reader(&mut cursor).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(n as usize, big.len());
        assert_eq!(h.finalize(), sha256(&big));
    }

    #[test]
    fn update_f32_le_slice_matches_update_u32_le_across_boundaries() {
        let special = [
            0.0_f32,
            -0.0_f32,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0_f32,
            -1.5_f32,
            f32::from_bits(0x7fc0_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for &len in &[0usize, 1, 15, 16, 17, 1023, 1024, 1025, 2500] {
            let mut vals = Vec::with_capacity(len);
            for i in 0..len {
                if i < special.len() {
                    vals.push(special[i]);
                } else {
                    let bits = ((i as u32).wrapping_mul(2_654_435_761)) ^ 0x3f80_0000;
                    vals.push(f32::from_bits(bits));
                }
            }
            for prefix in [&b""[..], &b"rustymetal.nb-lora-basis.v1\0"[..]] {
                let mut fast = Sha256::new();
                let mut naive = Sha256::new();
                if !prefix.is_empty() {
                    fast.update(prefix);
                    fast.update_u64_le(5);
                    naive.update(prefix);
                    naive.update_u64_le(5);
                }
                fast.update_f32_le_slice(&vals);
                for &v in &vals {
                    naive.update_u32_le(v.to_bits());
                }
                assert_eq!(
                    fast.finalize(),
                    naive.finalize(),
                    "len={len} prefix_len={}",
                    prefix.len()
                );
            }
        }
    }
}
