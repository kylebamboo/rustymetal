//! Block-H64 Stage-1 TurboQuant KV cache reference spec (`docs/FP_CONTRACT_TQ4.md`).
//!
//! Twin of `crates/kernels/src/msl/kv_tq4.metal`. Every floating-point operation goes through
//! [`crate::ops`] so GPU T2 Exact kernels match bit-for-bit (`0-ULP` via `to_bits()`).

use crate::fp::{CANONICAL_NAN_F16, canon, f16_to_f32, f32_to_f16};
use crate::kvcache::{Spec, attention_row};
use crate::ops::{add, div, mul, sqrt, sub};

/// Elements per Block-H64 Walsh-Hadamard block.
pub const BLOCK: usize = 64;
/// Packed `u32` words per Block-H64 block (8 nibbles/word, LSB-first).
pub const QS_WORDS_PER_BLOCK: usize = 8;

/// Packed code width for a Block-H64 quantizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodeWidth {
    Two = 2,
    Three = 3,
    Four = 4,
}

impl CodeWidth {
    /// Number of occupied words in a packed 64-channel block.
    pub const fn words(self) -> usize {
        BLOCK * self as usize / u32::BITS as usize
    }

    /// Pack 64 codes LSB-first. Each code contributes its low two, three, or four bits.
    /// At three bits, each group of 32 channels occupies exactly three words.
    pub fn pack(self, codes: &[u32; BLOCK]) -> [u32; QS_WORDS_PER_BLOCK] {
        let mut words = [0; QS_WORDS_PER_BLOCK];
        for (i, &code) in codes.iter().enumerate() {
            self.write(&mut words, i, code);
        }
        words
    }

    /// Unpack 64 codes in channel order.
    pub fn unpack(self, words: &[u32; QS_WORDS_PER_BLOCK]) -> [u32; BLOCK] {
        std::array::from_fn(|i| self.read(words, i))
    }

    fn write(self, words: &mut [u32; QS_WORDS_PER_BLOCK], i: usize, code: u32) {
        let width = self as usize;
        let bit = i * width;
        let word = bit / 32;
        let shift = bit % 32;
        let code = code & ((1 << width) - 1);
        words[word] |= code << shift;
        if shift + width > 32 {
            words[word + 1] |= code >> (32 - shift);
        }
    }

    fn read(self, words: &[u32; QS_WORDS_PER_BLOCK], i: usize) -> u32 {
        let width = self as usize;
        let bit = i * width;
        let word = bit / 32;
        let shift = bit % 32;
        let mut code = words[word] >> shift;
        if shift + width > 32 {
            code |= words[word + 1] << (32 - shift);
        }
        code & ((1 << width) - 1)
    }
}

/// Rows in a sealed temporal block.
pub const SEAL_ROWS: usize = 64;
/// Absolute prefix preserved in the activation store format.
pub const SINK_ROWS: usize = 16;
/// Rows reserved for one block and the largest speculative verification.
pub const TAIL_ROWS: usize = SEAL_ROWS + 16;

const C2: [u32; 2] = [0x3d67_7c23, 0x3e3f_ff2d];
const T2: [u32; 1] = [0x3df9_de36];
const C3: [u32; 4] = [0x3cf9_9a82, 0x3dc0_2b20, 0x3e2a_27e8, 0x3e87_1fb9];
const T3: [u32; 3] = [0x3d7e_91c0, 0x3e05_1ebc, 0x3e5c_33ad];

impl CodeWidth {
    fn centroid(self, code: u32) -> f32 {
        let positive: &[u32] = match self {
            Self::Two => &C2,
            Self::Three => &C3,
            Self::Four => &LUT_POS_BITS,
        };
        let code = code as usize;
        let n = positive.len();
        if code >= n {
            f32::from_bits(positive[code - n])
        } else {
            f32::from_bits(positive[n - 1 - code] ^ 0x8000_0000)
        }
    }

    fn quantize(self, x: f32) -> u32 {
        let thresholds: &[u32] = match self {
            Self::Two => &T2,
            Self::Three => &T3,
            Self::Four => return quantize_scalar(x),
        };
        let x = crate::fp::flush(x);
        let magnitude = f32::from_bits(x.to_bits() & 0x7fff_ffff);
        let bin = thresholds.iter().take_while(|&&b| magnitude >= f32::from_bits(b)).count();
        let n = thresholds.len() + 1;
        if x < 0.0 { (n - 1 - bin) as u32 } else { (n + bin) as u32 }
    }

    /// Decode one channel from the packed quantizer block and its F16 scale.
    pub fn decode(self, words: &[u32; QS_WORDS_PER_BLOCK], scale: u16, channel: usize) -> f32 {
        canon(mul(f16_to_f32(scale), self.centroid(self.read(words, channel))))
    }
}

/// F16 mean of a channel in one 64-token block, with ascending left fold.
pub fn seal_mean(rows: &[f32], stride: usize, channel: usize) -> u16 {
    let sum = (0..SEAL_ROWS).fold(0.0, |sum, i| add(sum, rows[i * stride + channel]));
    let bits = f32_to_f16(mul(sum, 0.015625));
    if f16_to_f32(bits).is_finite() { bits } else { CANONICAL_NAN_F16 }
}

/// Encode a 64-channel group after subtracting the stored temporal mean.
pub fn seal_block(
    row: &[f32; BLOCK],
    mean: &[u16; BLOCK],
    mask: u64,
    width: CodeWidth,
) -> ([u32; QS_WORDS_PER_BLOCK], u16) {
    let centered = std::array::from_fn(|i| sub(row[i], f16_to_f32(mean[i])));
    encode_rotated_width(&h64_forward(&centered, mask), width)
}

/// Supported Slice-1 head dimensions.
pub const SUPPORTED_HEAD_DIMS: &[usize] = &[64, 128, 256, 512];
/// Inclusive zero-norm / denominator threshold (`1e-30f`, exact binary32 `0x0da2_4260`).
pub const ZERO_NORM_EPS: f32 = 1e-30;
/// Exact scale factor `1 / sqrt(64) = 0.125 = 2^-3`.
const H64_SCALE: f32 = 0.125;

/// Positive centroids `C[8..=15]` of the 16-level symmetric `Beta(31.5, 31.5)` Lloyd-Max quantiser.
pub const LUT_POS_BITS: [u32; 8] = [
    0x3c82_689c,
    0x3d44_f9cb,
    0x3da6_86c9,
    0x3dee_909b,
    0x3e1e_a4cc,
    0x3e4b_a0f2,
    0x3e81_7de8,
    0x3ea9_5e22,
];

/// Full 16-entry antisymmetric centroid table `C[0..=15]` (`C[7 - j] = -C[8 + j]` via bit-31 XOR).
pub const LUT_C_BITS: [u32; 16] = [
    LUT_POS_BITS[7] ^ 0x8000_0000,
    LUT_POS_BITS[6] ^ 0x8000_0000,
    LUT_POS_BITS[5] ^ 0x8000_0000,
    LUT_POS_BITS[4] ^ 0x8000_0000,
    LUT_POS_BITS[3] ^ 0x8000_0000,
    LUT_POS_BITS[2] ^ 0x8000_0000,
    LUT_POS_BITS[1] ^ 0x8000_0000,
    LUT_POS_BITS[0] ^ 0x8000_0000,
    LUT_POS_BITS[0],
    LUT_POS_BITS[1],
    LUT_POS_BITS[2],
    LUT_POS_BITS[3],
    LUT_POS_BITS[4],
    LUT_POS_BITS[5],
    LUT_POS_BITS[6],
    LUT_POS_BITS[7],
];

/// Decision thresholds `T[0..=6]` (pinned literals; never derived from `C`).
pub const LUT_T_BITS: [u32; 7] = [
    0x3d03_170c,
    0x3d84_81d7,
    0x3dca_8bb2,
    0x3e0a_f68d,
    0x3e35_22df,
    0x3e67_4e61,
    0x3e95_6e05,
];

/// Centroid `C[idx]` as `f32`.
#[inline]
pub fn lut_c(idx: usize) -> f32 {
    f32::from_bits(LUT_C_BITS[idx])
}

/// Threshold `T[idx]` as `f32`.
#[inline]
pub fn lut_t(idx: usize) -> f32 {
    f32::from_bits(LUT_T_BITS[idx])
}

/// Branchless 3-step Lloyd-Max quantiser: ties `a >= T[i]` map to upper bin; strict `u < 0.0`
/// maps `-0.0` and `+0.0` identically to bin `8`.
#[inline]
pub fn quantize_scalar(u: f32) -> u32 {
    let u = crate::fp::flush(u);
    let a = f32::from_bits(u.to_bits() & 0x7fff_ffff);
    let mut idx = if a >= lut_t(3) { 4usize } else { 0usize };
    idx += if a >= lut_t(idx + 1) { 2usize } else { 0usize };
    idx += if a >= lut_t(idx) { 1usize } else { 0usize };
    if u < 0.0 { (7 - idx) as u32 } else { (8 + idx) as u32 }
}

/// SplitMix64 mixing function (matches `crates/reference/src/rng.rs:8-13`).
#[inline]
pub fn splitmix64(key: u64) -> u64 {
    let mut z = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Validate and pack `(kv_source_layer, kv_head, blk64, is_v)` into the 64-bit seed key.
pub fn seed_key(layer: u64, head: u64, blk64: u64, is_v: u8) -> Result<u64, String> {
    if layer > u32::MAX as u64 || head >= 65_536 || blk64 >= 32_768 || is_v > 1 {
        return Err(format!("tq4: seed field out of range: layer={layer} head={head} blk64={blk64}"));
    }
    Ok((layer << 32) | ((head & 0xffff) << 16) | ((blk64 & 0x7fff) << 1) | (is_v as u64))
}

/// Rademacher sign mask for one Block-H64 block.
pub fn sign_mask(layer: u64, head: u64, blk64: u64, is_v: bool) -> Result<u64, String> {
    Ok(splitmix64(seed_key(layer, head, blk64, u8::from(is_v))?))
}

/// Check Slice-1 head dimension support (`64`, `128`, `256`, `512`).
pub fn check_head_dim(d: usize) -> Result<(), String> {
    if SUPPORTED_HEAD_DIMS.contains(&d) {
        Ok(())
    } else {
        Err(format!("kv_tq4: head_dim {d} is not supported in Slice 1 (expected 64, 128, 256, or 512)"))
    }
}

/// Check `h > 0`, `hkv > 0`, and `h % hkv == 0`.
pub fn check_heads(layer: u64, head: u64, h: usize, hkv: usize) -> Result<(), String> {
    if h == 0 || hkv == 0 || !h.is_multiple_of(hkv) {
        return Err(format!("tq4: seed field out of range: layer={layer} head={head} blk64=0"));
    }
    Ok(())
}

/// Flip sign bit (bit 31) of element `i` iff bit `i` of `mask` is 1. Pure bit op (no flush).
#[inline]
fn apply_signs(x: &mut [f32; BLOCK], mask: u64) {
    for (i, v) in x.iter_mut().enumerate() {
        if ((mask >> i) & 1) == 1 {
            *v = f32::from_bits(v.to_bits() ^ 0x8000_0000);
        }
    }
}

/// Core 16-lane x `float4` `H_64` butterfly + exact `* 0.125` scaling.
/// Matches `simd_shuffle_xor(v, m)` for `m = 1, 2, 4, 8` with `upper ? sub(peer, v) : add(v, peer)`.
fn h64_butterfly(x: &mut [f32; BLOCK]) {
    let mut lanes = [[0.0f32; 4]; 16];
    for (sub_id, lane) in lanes.iter_mut().enumerate() {
        let base = 4 * sub_id;
        let (v0, v1, v2, v3) = (x[base], x[base + 1], x[base + 2], x[base + 3]);
        let a0 = add(v0, v1);
        let a1 = sub(v0, v1);
        let a2 = add(v2, v3);
        let a3 = sub(v2, v3);
        lane[0] = add(a0, a2);
        lane[1] = add(a1, a3);
        lane[2] = sub(a0, a2);
        lane[3] = sub(a1, a3);
    }
    for m in [1usize, 2, 4, 8] {
        let prev = lanes;
        for (sub_id, lane) in lanes.iter_mut().enumerate() {
            let peer = prev[sub_id ^ m];
            let cur = prev[sub_id];
            if (sub_id & m) != 0 {
                for c in 0..4 {
                    lane[c] = sub(peer[c], cur[c]);
                }
            } else {
                for c in 0..4 {
                    lane[c] = add(cur[c], peer[c]);
                }
            }
        }
    }
    for (sub_id, lane) in lanes.iter().enumerate() {
        let base = 4 * sub_id;
        for c in 0..4 {
            x[base + c] = mul(lane[c], H64_SCALE);
        }
    }
}

/// Forward orthogonal Block-H64 transform `R_X x = 0.125 * H_64 * diag(s) * x`.
pub fn h64_forward(input: &[f32; BLOCK], mask: u64) -> [f32; BLOCK] {
    let mut x = *input;
    apply_signs(&mut x, mask);
    h64_butterfly(&mut x);
    x
}

/// Inverse orthogonal Block-H64 transform `R_V^T y = diag(s) * 0.125 * H_64 * y`.
pub fn h64_inverse(input: &[f32; BLOCK], mask: u64) -> [f32; BLOCK] {
    let mut x = *input;
    h64_butterfly(&mut x);
    apply_signs(&mut x, mask);
    x
}

/// Write-only balanced fold tree matching 16-lane `tq4_sub_sum<16>(t2_pairwise_dot4(a, b))`.
pub fn tree_dot64(a: &[f32; BLOCK], b: &[f32; BLOCK]) -> f32 {
    let mut t = [0.0f32; 16];
    for (sub_id, slot) in t.iter_mut().enumerate() {
        let i = 4 * sub_id;
        let p0 = mul(a[i], b[i]);
        let p1 = mul(a[i + 1], b[i + 1]);
        let p2 = mul(a[i + 2], b[i + 2]);
        let p3 = mul(a[i + 3], b[i + 3]);
        *slot = add(add(p0, p1), add(p2, p3));
    }
    for m in [1usize, 2, 4, 8] {
        let prev = t;
        for (sub_id, slot) in t.iter_mut().enumerate() {
            *slot = add(prev[sub_id], prev[sub_id ^ m]);
        }
    }
    t[0]
}

/// Encode one 64-dim block (already unrotated input) into `(qs[8], meta_f16)`.
pub fn encode_block(x: &[f32; BLOCK], mask: u64) -> ([u32; QS_WORDS_PER_BLOCK], u16) {
    let rx = h64_forward(x, mask);
    encode_rotated_block(&rx)
}

/// Encode an already-rotated 64-dim block `rx` into `(qs[8], meta_f16)`.
pub fn encode_rotated_block(rx: &[f32; BLOCK]) -> ([u32; QS_WORDS_PER_BLOCK], u16) {
    encode_rotated_width(rx, CodeWidth::Four)
}

fn encode_rotated_width(rx: &[f32; BLOCK], width: CodeWidth) -> ([u32; QS_WORDS_PER_BLOCK], u16) {
    let sq = tree_dot64(rx, rx);
    if !sq.is_finite() {
        return ([0u32; QS_WORDS_PER_BLOCK], CANONICAL_NAN_F16);
    }
    if sq <= ZERO_NORM_EPS {
        return ([0u32; QS_WORDS_PER_BLOCK], 0x0000);
    }
    let inv_norm = div(1.0, sqrt(sq));
    let mut c = [0.0f32; BLOCK];
    let mut qs = [0u32; QS_WORDS_PER_BLOCK];
    for i in 0..BLOCK {
        let u = mul(rx[i], inv_norm);
        let q = width.quantize(u);
        c[i] = width.centroid(q);
        width.write(&mut qs, i, q);
    }
    let num = tree_dot64(rx, &c);
    let den = tree_dot64(&c, &c);
    if den <= ZERO_NORM_EPS || num == 0.0 {
        return ([0u32; QS_WORDS_PER_BLOCK], 0x0000);
    }
    let denom = if den > ZERO_NORM_EPS { den } else { ZERO_NORM_EPS };
    let sigma = div(num, denom);
    let h = f32_to_f16(sigma);
    if !f16_to_f32(h).is_finite() {
        return ([0u32; QS_WORDS_PER_BLOCK], CANONICAL_NAN_F16);
    }
    (qs, h)
}

/// Decode one Block-H64 block from `(qs[8], meta_f16)` into rotated-space `f32` values.
pub fn decode_block(qs: &[u32; QS_WORDS_PER_BLOCK], meta: u16) -> [f32; BLOCK] {
    let scale = f16_to_f32(meta);
    let mut out = [0.0f32; BLOCK];
    for (i, slot) in out.iter_mut().enumerate() {
        let q = CodeWidth::Four.read(qs, i) as usize;
        *slot = canon(mul(scale, lut_c(q)));
    }
    out
}

/// Encode a full head row (`d in {64, 128, 256, 512}`) into SoA `(qs, meta)`.
pub fn encode_row(x: &[f32], layer: u64, head: u64, is_v: bool) -> Result<(Vec<u32>, Vec<u16>), String> {
    let d = x.len();
    check_head_dim(d)?;
    let n_blk = d / BLOCK;
    let mut qs = Vec::with_capacity(n_blk * QS_WORDS_PER_BLOCK);
    let mut meta = Vec::with_capacity(n_blk);
    for b in 0..n_blk {
        let mask = sign_mask(layer, head, b as u64, is_v)?;
        let mut blk = [0.0f32; BLOCK];
        blk.copy_from_slice(&x[b * BLOCK..(b + 1) * BLOCK]);
        let (qb, mb) = encode_block(&blk, mask);
        qs.extend_from_slice(&qb);
        meta.push(mb);
    }
    Ok((qs, meta))
}

/// Decode a full head row from SoA `(qs, meta)` into rotated-space `f32` values.
pub fn decode_row(qs: &[u32], meta: &[u16], d: usize) -> Result<Vec<f32>, String> {
    check_head_dim(d)?;
    let n_blk = d / BLOCK;
    if qs.len() != n_blk * QS_WORDS_PER_BLOCK || meta.len() != n_blk {
        return Err(format!("kv_tq4: invalid SoA plane shapes qs={:?} meta={:?} for head_dim={d}", qs.len(), meta.len()));
    }
    let mut out = Vec::with_capacity(d);
    for (b, &m) in meta.iter().enumerate() {
        let mut qb = [0u32; QS_WORDS_PER_BLOCK];
        qb.copy_from_slice(&qs[b * QS_WORDS_PER_BLOCK..(b + 1) * QS_WORDS_PER_BLOCK]);
        out.extend_from_slice(&decode_block(&qb, m));
    }
    Ok(out)
}

/// Rotate a query row forward with `R_K` (or inverse with `R_V^T` when `inverse == true`).
pub fn rotate_row(x: &[f32], layer: u64, head: u64, is_v: bool, inverse: bool) -> Result<Vec<f32>, String> {
    let d = x.len();
    check_head_dim(d)?;
    let mut out = Vec::with_capacity(d);
    for b in 0..d / BLOCK {
        let mask = sign_mask(layer, head, b as u64, is_v)?;
        let mut blk = [0.0f32; BLOCK];
        blk.copy_from_slice(&x[b * BLOCK..(b + 1) * BLOCK]);
        let r = if inverse { h64_inverse(&blk, mask) } else { h64_forward(&blk, mask) };
        out.extend_from_slice(&r);
    }
    Ok(out)
}

/// T2 Exact `Tq4` attention for one query row at position `p`.
/// Returns raw `f32` values (caller stores with `spec.dt.store`).
#[allow(clippy::too_many_arguments)]
pub fn attention_row_tq4<'a>(
    spec: &Spec,
    layer: u64,
    kv_head: u64,
    q: &[f32],
    k_hat: impl Fn(usize) -> &'a [f32],
    v_hat: impl Fn(usize) -> &'a [f32],
    p: usize,
) -> Result<Vec<f32>, String> {
    let q_rot = rotate_row(q, layer, kv_head, false, false)?;
    let o_tilde = attention_row(spec, &q_rot, k_hat, v_hat, p);
    rotate_row(&o_tilde, layer, kv_head, true, true)
}

/// T2 Exact `TqK8V4` attention for one query row at position `p`.
/// Keys are unrotated `Q8`-dequantised rows; `q` is unrotated; values are `Tq4`-decoded with `R_V^T` epilogue.
#[allow(clippy::too_many_arguments)]
pub fn attention_row_tq_k8v4<'a>(
    spec: &Spec,
    layer: u64,
    kv_head: u64,
    q: &[f32],
    k_q8_deq: impl Fn(usize) -> &'a [f32],
    v_hat: impl Fn(usize) -> &'a [f32],
    p: usize,
) -> Result<Vec<f32>, String> {
    let o_tilde = attention_row(spec, q, k_q8_deq, v_hat, p);
    rotate_row(&o_tilde, layer, kv_head, true, true)
}

/// Exact streaming attention over three-region stores for a single visible query row.
#[allow(clippy::too_many_arguments)]
pub fn sealed_attention_row(
    q: &[f32], layer: u64, head: u64, sealed: usize, end: usize, scale: f32, zero_sink: bool,
    key: impl Fn(usize, usize) -> f32, value: impl Fn(usize, usize) -> f32,
    mean_k: impl Fn(usize, usize) -> f32, mean_v: impl Fn(usize, usize) -> f32,
    relative: impl Fn(usize) -> f32,
    read_live: impl Fn(usize) -> bool,
) -> Result<Vec<f32>, String> {
    use crate::math::exp_f32;
    let qr = rotate_row(q, layer, head, false, false)?;
    let mut dense = vec![0.0; q.len()];
    let mut rotated = vec![0.0; q.len()];
    let (mut norm, mut max, mut block_mass, mut bias) = (if zero_sink { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0);
    let end_sealed = SINK_ROWS + sealed;
    for j in 0..end {
        let packed = (SINK_ROWS..end_sealed).contains(&j) && !read_live(j);
        let block = j.saturating_sub(SINK_ROWS) / SEAL_ROWS;
        if packed && (j - SINK_ROWS).is_multiple_of(SEAL_ROWS) {
            bias = q.iter().enumerate().fold(0.0, |sum, (c, &x)| add(sum, mul(x, mean_k(block, c))));
            block_mass = 0.0;
        }
        let query = if packed { &qr } else { q };
        let dot = query.iter().enumerate().fold(0.0, |sum, (c, &x)| add(sum, mul(x, key(j, c))));
        let score = mul(scale, if packed { add(dot, bias) } else { dot });
        let score = if zero_sink { add(score, relative(j)) } else { score };
        if !score.is_finite() {
            return Ok(vec![f32::from_bits(crate::fp::CANONICAL_NAN_F32); q.len()]);
        }
        let new_max = if norm == 0.0 || score > max { score } else { max };
        let alpha = if norm == 0.0 { 0.0 } else { exp_f32(sub(max, new_max)) };
        let weight = exp_f32(sub(score, new_max));
        norm = add(mul(norm, alpha), weight);
        max = new_max;
        for (x, y) in dense.iter_mut().zip(&mut rotated) {
            *x = mul(*x, alpha);
            *y = mul(*y, alpha);
        }
        let acc = if packed { &mut rotated } else { &mut dense };
        for (c, x) in acc.iter_mut().enumerate() {
            *x = add(*x, mul(weight, value(j, c)));
        }
        if packed {
            block_mass = add(mul(block_mass, alpha), weight);
            if (j + 1 - SINK_ROWS).is_multiple_of(SEAL_ROWS) || j + 1 == end {
                for (c, x) in dense.iter_mut().enumerate() {
                    *x = add(*x, mul(block_mass, mean_v(block, c)));
                }
            }
        }
    }
    let rotated = rotate_row(&rotated, layer, head, true, true)?;
    Ok(dense.into_iter().zip(rotated).map(|(a, b)| canon(div(add(a, b), norm))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn tq4_golden_masks_and_seed_bounds() {
        let cases = [
            (0u64, 0u64, 0u64, false, 0xe220_a839_7b1d_cdafu64),
            (0, 0, 0, true, 0x910a_2dec_8902_5cc1),
            (7, 3, 1, false, 0xd7c7_26d1_5ecb_916e),
            (31, 7, 3, true, 0x049f_07b4_a886_f0fa),
            (3, 0, 0, false, 0x4fad_8879_896d_31fb),
        ];
        for (l, h, b, is_v, want) in cases {
            assert_eq!(sign_mask(l, h, b, is_v).unwrap(), want, "({l},{h},{b},{is_v})");
        }
        assert_eq!(
            seed_key(u32::MAX as u64 + 1, 0, 0, 0).unwrap_err(),
            "tq4: seed field out of range: layer=4294967296 head=0 blk64=0"
        );
        assert_eq!(
            seed_key(1, 65_536, 0, 0).unwrap_err(),
            "tq4: seed field out of range: layer=1 head=65536 blk64=0"
        );
        assert_eq!(
            seed_key(1, 2, 32_768, 1).unwrap_err(),
            "tq4: seed field out of range: layer=1 head=2 blk64=32768"
        );
        assert_eq!(
            seed_key(1, 2, 3, 2).unwrap_err(),
            "tq4: seed field out of range: layer=1 head=2 blk64=3"
        );
    }

    #[test]
    fn tq4_lut_monotonic_and_sign_ties() {
        for i in 0..6 {
            assert!(lut_t(i) < lut_t(i + 1), "T[{i}] < T[{}]", i + 1);
        }
        for i in 0..15 {
            assert!(lut_c(i) < lut_c(i + 1), "C[{i}] < C[{}]", i + 1);
        }
        assert!(lut_t(0) > 0.0);
        // Both +0.0 and -0.0 map to bin 8 (strict u < 0.0).
        assert_eq!(quantize_scalar(0.0), 8);
        assert_eq!(quantize_scalar(-0.0), 8);
        // Ties a >= T[i] map to upper bin.
        for i in 0..7 {
            let t = lut_t(i);
            assert_eq!(quantize_scalar(t), 9 + i as u32);
            assert_eq!(quantize_scalar(-t), 6 - i as u32);
            let below = f32::from_bits(t.to_bits() - 1);
            assert_eq!(quantize_scalar(below), 8 + i as u32);
            assert_eq!(quantize_scalar(-below), 7 - i as u32);
        }
    }

    #[test]
    fn tq4_encode_poison_zero_norm_and_f16_overflow() {
        let mask = sign_mask(0, 0, 0, false).unwrap();
        // Zero and -0.0 block -> meta=0x0000, qs=0; decode yields -0.0 per dim.
        let (qs, meta) = encode_block(&[-0.0; BLOCK], mask);
        assert_eq!(meta, 0x0000);
        assert_eq!(qs, [0u32; QS_WORDS_PER_BLOCK]);
        let dec = decode_block(&qs, meta);
        assert!(dec.iter().all(|v| v.to_bits() == 0x8000_0000));
        // Tiny norm (sq <= 1e-30f) -> meta=0x0000, qs=0.
        let (qs, meta) = encode_block(&[1e-35; BLOCK], mask);
        assert_eq!(meta, 0x0000);
        assert_eq!(qs, [0u32; QS_WORDS_PER_BLOCK]);
        // Non-finite input -> CANONICAL_NAN_F16, qs=0.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = [0.5f32; BLOCK];
            x[17] = bad;
            let (qs, meta) = encode_block(&x, mask);
            assert_eq!(meta, CANONICAL_NAN_F16);
            assert_eq!(qs, [0u32; QS_WORDS_PER_BLOCK]);
            assert!(decode_block(&qs, meta).iter().all(|v| v.is_nan()));
        }
        // f16 overflow (|sigma| >= 65520.0) -> CANONICAL_NAN_F16, qs=0 (never +-Inf).
        let mut rx = [0.0f32; BLOCK];
        rx[0] = 65_520.0 * 10.0;
        let (qs, meta) = encode_rotated_block(&rx);
        assert_eq!(meta, CANONICAL_NAN_F16);
        assert_eq!(qs, [0u32; QS_WORDS_PER_BLOCK]);
        rx[0] = -65_520.0 * 10.0;
        let (qs, meta) = encode_rotated_block(&rx);
        assert_eq!(meta, CANONICAL_NAN_F16);
        assert_eq!(qs, [0u32; QS_WORDS_PER_BLOCK]);
        // Head dim, head divisibility, and SoA shape error strings (Design Lock).
        assert_eq!(
            check_head_dim(96).unwrap_err(),
            "kv_tq4: head_dim 96 is not supported in Slice 1 (expected 64, 128, 256, or 512)"
        );
        assert_eq!(
            check_heads(2, 5, 6, 4).unwrap_err(),
            "tq4: seed field out of range: layer=2 head=5 blk64=0"
        );
        assert_eq!(
            check_heads(2, 5, 0, 4).unwrap_err(),
            "tq4: seed field out of range: layer=2 head=5 blk64=0"
        );
        assert_eq!(
            decode_row(&[0u32; 4], &[0u16; 1], 64).unwrap_err(),
            "kv_tq4: invalid SoA plane shapes qs=4 meta=1 for head_dim=64"
        );
    }

    #[test]
    fn tq4_h64_roundtrip_orthogonality() {
        let mut rng = Rng::new(42);
        let mask = sign_mask(7, 3, 1, false).unwrap();
        let mut x = [0.0f32; BLOCK];
        for v in &mut x {
            *v = rng.uniform(-1.0, 1.0);
        }
        let y = h64_forward(&x, mask);
        let back = h64_inverse(&y, mask);
        let max_err = crate::check::max_abs_diff(&x, &back);
        assert!(max_err < 1e-5, "max_err={max_err}");
    }
}
