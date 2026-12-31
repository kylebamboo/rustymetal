//! Test-only buffer-only SHA-256 verifier (for canonical 5-table digest verification) and
//! independent one-bit-at-a-time STQ circular bit-ring oracle.

use super::super::tables::{EffectiveWindow, StqCodebookRow, StqTable};
use super::super::unpack::{STQ_TILE_DIM, STQ_TILE_ELEMS, decode_pair1_state, decode_spec1_state};
use crate::transcode::exl3::trellis::LANE_PERM;

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

/// Pure buffer-only FIPS 180-4 SHA-256 (zero external crates, test-only).
pub(super) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub(super) fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Compute Sushi's canonical 8-hex-digit table digest directly from the compiled Rust table rows.
pub(super) fn compute_table_digest(table: StqTable) -> String {
    let mut text = String::new();
    let fields = table.field_count();
    let mut n = table.n_lo();
    while n <= table.n_hi() {
        let Some(row) = table.row_fields(n) else {
            panic!("missing canonical row n={n} for {}", table.name());
        };
        text.push_str(&format!("{n}"));
        for &val in &row[..fields] {
            text.push_str(&format!(",{val:08x}"));
        }
        text.push('\n');
        n = n.saturating_add(2);
    }
    let hash = sha256(text.as_bytes());
    hex_lower(&hash[..4])
}

/// Independent one-bit-at-a-time circular bit-ring reader (`[e - w, e) mod (16 * n)`, MSB first).
pub(super) fn extract_state_bit_by_bit(tile_bytes: &[u8], n: usize, t: usize, width: usize) -> u32 {
    let total = 16 * n;
    let end = ((t + 1) * n) >> 4;
    let start = (end + total - width) % total;
    let mut state = 0u32;
    for step in 0..width {
        let pos = (start + step) % total;
        let word_idx = pos / 32;
        let bit_in_word = 31 - (pos % 32); // MSB-first inside recombined u32
        let off = word_idx * 4;
        let lo = u16::from_le_bytes([tile_bytes[off], tile_bytes[off + 1]]);
        let hi = u16::from_le_bytes([tile_bytes[off + 2], tile_bytes[off + 3]]);
        let word = u32::from(lo) | (u32::from(hi) << 16);
        let bit = (word >> bit_in_word) & 1;
        state = (state << 1) | bit;
    }
    state
}

/// Independent reference subtile unpacker driven purely by `extract_state_bit_by_bit`.
pub(super) fn unpack_subtile_bit_oracle(
    tile_bytes: &[u8],
    n: usize,
    window: EffectiveWindow,
    row: StqCodebookRow,
) -> [u16; STQ_TILE_ELEMS] {
    let mut out = [0u16; STQ_TILE_ELEMS];
    let width = usize::from(window.bits());
    match row {
        StqCodebookRow::Spec1(sr) => {
            for (t, &(r, c)) in LANE_PERM.iter().enumerate() {
                let cw = extract_state_bit_by_bit(tile_bytes, n, t, width);
                out[usize::from(r) * STQ_TILE_DIM + usize::from(c)] = decode_spec1_state(cw, sr);
            }
        }
        StqCodebookRow::Pair1(pr) => {
            for j in 0..128usize {
                let cw = extract_state_bit_by_bit(tile_bytes, n, 2 * j + 1, width);
                let [w0, w1] = decode_pair1_state(cw, pr);
                let (r0, c0) = LANE_PERM[2 * j];
                let (r1, c1) = LANE_PERM[2 * j + 1];
                out[usize::from(r0) * STQ_TILE_DIM + usize::from(c0)] = w0;
                out[usize::from(r1) * STQ_TILE_DIM + usize::from(c1)] = w1;
            }
        }
    }
    out
}
