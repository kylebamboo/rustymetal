//! GGUF block quantisation, the encoder: f32 rows in, Q8_0 / Q4_K / Q6_K blocks out.
//!
//! Pinned in docs/FP_CONTRACT.md, "GGUF quantisation (encoder)"; derivation in
//! docs/QUANTIZE.md. Mirrors the GGUF reference's `quantize_row_q8_0_ref`, `quantize_row_q4_K_ref` and
//! `quantize_row_q6_K_ref` (`ggml/src/ggml-quants.c`, the path the reference quantiser takes without an
//! imatrix) and, with importance weights, `quantize_row_q4_K_impl` and `quantize_row_q6_K_impl`
//! (the `--imatrix` path) op for op, with every `a*b + c` that the Homebrew build of the GGUF reference
//! contracts into an fma written as `fma` and every site it leaves unfused written as `mul`
//! then `add`.
//!
//! Arithmetic is plain IEEE-754 binary32 with subnormals kept (`reference::ops::ieee`), as
//! llama.cpp computes on the CPU (macOS arm64 leaves `FPCR.FZ` off), not the GPU-semantics
//! `reference::ops` (DAZ/FTZ) the rest of the crate uses.
//!
//! Deterministic by construction: only `reference::ops::ieee` and exact operations (comparisons,
//! `abs`, negation, small int <-> f32 conversions, bit extraction). The output is exactly the
//! GGUF block bytes that `reference::gguf::repack` (and the GGUF reference) read.

use crate::fp::{f16_to_f32, f32_to_f16};
use crate::gguf::GgufFormat;
use crate::ops::ieee::{add, div, fma, mul, round, sqrt, sub};

mod iq1;
mod iq2;
mod iq2_tables;
mod iq3;
mod lowbit;
mod nvfp4_scaled;
mod mxfp4;
mod q2_iq4;
mod q3_legacy;
mod weighted;
#[cfg(test)]
mod iq1_tests;
#[cfg(test)]
mod iq2_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tq_tests;

pub use iq1::{quantize_iq1_m, quantize_iq1_s};
pub use iq2::{quantize_iq2_s, quantize_iq2_xs, quantize_iq2_xxs};
pub use iq3::{quantize_iq3_s, quantize_iq3_xxs};
pub use nvfp4_scaled::{encode_nvfp4_scaled, nvfp4_slice_scale};
pub use lowbit::{quantize_nvfp4, quantize_ptq1_0, quantize_q1_0, quantize_q2_0, quantize_tq1_0, quantize_tq2_0};
pub use mxfp4::quantize_mxfp4;
pub use q2_iq4::{quantize_iq4_nl, quantize_iq4_xs, quantize_q2_k};
pub use q3_legacy::{quantize_q3_k, quantize_q4_0, quantize_q4_1, quantize_q5_1};
use weighted::quantize_q45_k_weighted;

/// GGUF reference `GROUP_MAX_EPS` (1e-15f, bits 0x26901d7d).
const GROUP_MAX_EPS: f32 = 1e-15;
/// The `rdelta` of make_qkx2 and the step of make_qx's search grid (0.1f).
const TENTH: f32 = 0.1;

/// Quantise `row` (a whole number of blocks; rows may be concatenated) to `fmt`'s GGUF blocks.
///
/// `weights` are optional per-value importance weights (the GGUF reference's `quant_weights`, one per
/// value of `row`, e.g. an imatrix's per-column values repeated for every row). All 26 `GgufFormat`
/// variants are supported: `None` runs the unweighted `_ref` path (except `IQ2_XXS`, `IQ2_XS`, and
/// `IQ1_S`, which fail closed without importance weights), `Some` runs the weighted path for K-quants,
/// legacy 4/5-bit, and IQ formats (and is ignored by `Q8_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0`,
/// `PTQ1_0`, `TQ1_0`, and `TQ2_0`). Every format is pinned in `docs/FP_CONTRACT*.md`.
pub fn quantize(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    match fmt {
        GgufFormat::Q8_0 => quantize_q8_0(row, weights),
        GgufFormat::Q4K => quantize_q4_k(row, weights),
        GgufFormat::Q6K => quantize_q6_k(row, weights),
        GgufFormat::Q5K => quantize_q5_k(row, weights),
        GgufFormat::Q3K => quantize_q3_k(row, weights),
        GgufFormat::Q2K => quantize_q2_k(row, weights),
        GgufFormat::Q4_0 => quantize_q4_0(row, weights),
        GgufFormat::Q5_0 => quantize_q5_0(row, weights),
        GgufFormat::Q4_1 => quantize_q4_1(row, weights),
        GgufFormat::Q5_1 => quantize_q5_1(row, weights),
        GgufFormat::IQ4NL => quantize_iq4_nl(row, weights),
        GgufFormat::IQ4XS => quantize_iq4_xs(row, weights),
        GgufFormat::IQ3XXS => quantize_iq3_xxs(row, weights),
        GgufFormat::IQ3S => quantize_iq3_s(row, weights),
        GgufFormat::IQ2XXS => quantize_iq2_xxs(row, weights),
        GgufFormat::IQ2XS => quantize_iq2_xs(row, weights),
        GgufFormat::IQ2S => quantize_iq2_s(row, weights),
        GgufFormat::IQ1S => quantize_iq1_s(row, weights),
        GgufFormat::IQ1M => quantize_iq1_m(row, weights),
        GgufFormat::MXFP4 => quantize_mxfp4(row, weights),
        GgufFormat::NVFP4 => quantize_nvfp4(row, weights),
        GgufFormat::Q1_0 => quantize_q1_0(row, weights),
        GgufFormat::Q2_0 => quantize_q2_0(row, weights),
        GgufFormat::PTQ1_0 => quantize_ptq1_0(row, weights),
        GgufFormat::TQ1_0 => quantize_tq1_0(row, weights),
        GgufFormat::TQ2_0 => quantize_tq2_0(row, weights),
    }
}

/// Zero-allocation cursor writing encoded GGUF blocks directly into a pre-allocated output slice.
pub(super) struct OutBuf<'a> {
    dst: &'a mut [u8],
    pos: usize,
}

impl<'a> OutBuf<'a> {
    #[inline]
    pub(super) fn new(dst: &'a mut [u8]) -> Self {
        Self { dst, pos: 0 }
    }

    #[inline]
    pub(super) fn push(&mut self, b: u8) {
        self.dst[self.pos] = b;
        self.pos += 1;
    }

    #[inline]
    pub(super) fn extend_from_slice(&mut self, s: &[u8]) {
        let end = self.pos + s.len();
        self.dst[self.pos..end].copy_from_slice(s);
        self.pos = end;
    }

    #[inline]
    pub(super) fn extend<I: IntoIterator<Item = u8>>(&mut self, iter: I) {
        for b in iter {
            self.push(b);
        }
    }
}

/// Eagerly initialize any static `OnceLock` lookup tables required by `fmt` (`IQ1`/`IQ2`/`IQ3`)
/// before a caller allocates live conversion slabs, guaranteeing zero per-call heap allocations
/// inside [`quantize_row_into`].
pub fn warm_tables(fmt: GgufFormat) {
    match fmt {
        GgufFormat::IQ3XXS => iq3::warm_xxs(),
        GgufFormat::IQ3S => iq3::warm_s(),
        GgufFormat::IQ2XXS => {
            let _ = iq2_tables::iq2_xxs_tables();
        }
        GgufFormat::IQ2XS => {
            let _ = iq2_tables::iq2_xs_tables();
        }
        GgufFormat::IQ2S => {
            let _ = iq2_tables::iq2_s_tables();
        }
        GgufFormat::IQ1S | GgufFormat::IQ1M => {
            let _ = iq2_tables::iq1_tables();
        }
        _ => {}
    }
}

/// Quantise one tensor row `row` directly into pre-allocated `out` with zero per-call heap
/// allocations after [`warm_tables(fmt)`](warm_tables), preserving whole-row `sigma2` statistics
/// for weighted `Q4_0`, `Q4_1`, `Q5_0`, and `Q5_1`.
pub fn quantize_row_into(
    fmt: GgufFormat,
    row: &[f32],
    weights: Option<&[f32]>,
    out: &mut [u8],
) -> Result<(), String> {
    let qk = fmt.block_elems();
    let bb = fmt.block_bytes();
    if !row.len().is_multiple_of(qk) {
        return Err(format!("{}: row of {} values is not a multiple of {qk}", fmt.name(), row.len()));
    }
    let expected_out = (row.len() / qk) * bb;
    if out.len() != expected_out {
        return Err(format!(
            "{}: output buffer length {} does not match expected {expected_out}",
            fmt.name(),
            out.len()
        ));
    }
    let qw = if fmt == GgufFormat::Q8_0 {
        if let Some(w) = weights.filter(|w| w.len() != row.len()) {
            return Err(format!("q8_0: {} weights for {} values", w.len(), row.len()));
        }
        None
    } else {
        prepare_weights(fmt, row, weights)?
    };
    let x = prepare(fmt, row)?;
    if matches!(fmt, GgufFormat::IQ2XXS | GgufFormat::IQ2XS | GgufFormat::IQ1S) && qw.is_none() {
        return Err(format!("{}: importance weights are required", fmt.name()));
    }
    if x.is_empty() {
        return Ok(());
    }
    match fmt {
        GgufFormat::Q4_0 => q3_legacy::quantize_q4_0_into(x, qw, out),
        GgufFormat::Q5_0 => quantize_q5_0_into(x, qw, out),
        GgufFormat::Q4_1 | GgufFormat::Q5_1 => q3_legacy::quantize_x_1_into(fmt, x, qw, out),
        GgufFormat::Q8_0 => quantize_q8_0_into(x, &mut OutBuf::new(out)),
        GgufFormat::Q4K | GgufFormat::Q5K => quantize_q45_k_into(fmt, x, qw, &mut OutBuf::new(out)),
        GgufFormat::Q6K => quantize_q6_k_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::Q3K => q3_legacy::quantize_q3_k_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::Q2K => q2_iq4::quantize_q2_k_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ4NL => q2_iq4::quantize_iq4_nl_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ4XS => q2_iq4::quantize_iq4_xs_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ3XXS => iq3::quantize_iq3_xxs_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ3S => iq3::quantize_iq3_s_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ2XXS => iq2::quantize_iq2_xxs_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ2XS => iq2::quantize_iq2_xs_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ2S => iq2::quantize_iq2_s_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ1S => iq1::quantize_iq1_s_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::IQ1M => iq1::quantize_iq1_m_into(x, qw, &mut OutBuf::new(out)),
        GgufFormat::MXFP4 => {
            mxfp4::quantize_mxfp4_into(x, &mut OutBuf::new(out));
            Ok(())
        }
        GgufFormat::NVFP4 => {
            lowbit::quantize_nvfp4_into(x, &mut OutBuf::new(out));
            Ok(())
        }
        GgufFormat::Q1_0 => lowbit::quantize_q1_0_into(x, &mut OutBuf::new(out)),
        GgufFormat::Q2_0 => lowbit::quantize_q2_0_into(x, &mut OutBuf::new(out)),
        GgufFormat::PTQ1_0 => lowbit::quantize_ptq1_0_into(x, &mut OutBuf::new(out)),
        GgufFormat::TQ1_0 => lowbit::quantize_tq1_0_into(x, &mut OutBuf::new(out)),
        GgufFormat::TQ2_0 => lowbit::quantize_tq2_0_into(x, &mut OutBuf::new(out)),
    }
}

/// Validate optional importance weights: one finite, non-negative value per input value
/// (subnormals and `-0.0` are kept, IEEE, as in llama.cpp).
fn prepare_weights<'a>(fmt: GgufFormat, row: &[f32], weights: Option<&'a [f32]>) -> Result<Option<&'a [f32]>, String> {
    let Some(w) = weights else { return Ok(None) };
    if w.len() != row.len() {
        return Err(format!("{}: {} weights for {} values", fmt.name(), w.len(), row.len()));
    }
    if let Some(i) = w.iter().position(|v| !v.is_finite()) {
        return Err(format!("{}: weight {} at index {i} is not finite", fmt.name(), w[i]));
    }
    if let Some(i) = w.iter().position(|&v| v < 0.0) {
        return Err(format!("{}: weight {} at index {i} is negative", fmt.name(), w[i]));
    }
    Ok(Some(w))
}

/// Check the length and finiteness of `row` (subnormals kept, IEEE).
fn prepare(fmt: GgufFormat, row: &[f32]) -> Result<&[f32], String> {
    let qk = fmt.block_elems();
    if !row.len().is_multiple_of(qk) {
        return Err(format!("{}: row of {} values is not a multiple of {qk}", fmt.name(), row.len()));
    }
    if let Some(i) = row.iter().position(|v| !v.is_finite()) {
        return Err(format!("{}: value {} at index {i} is not finite", fmt.name(), row[i]));
    }
    Ok(row)
}

/// f16 bits of a block scale; an error if it overflows to infinity (or is NaN).
fn scale16(fmt: GgufFormat, v: f32, block: usize, what: &str) -> Result<u16, String> {
    const F16_EXP_MASK: u16 = 0x7c00;
    let h = f32_to_f16(v);
    if h & F16_EXP_MASK == F16_EXP_MASK {
        return Err(format!("{}: block {block}: {what} {v:e} is not representable in f16 (input too large)", fmt.name()));
    }
    Ok(h)
}

#[test]
fn scale16_accepts_max_finite_and_rejects_infinity_and_nan() {
    let fmt = GgufFormat::Q8_0;
    assert_eq!(scale16(fmt, 65_504.0, 3, "d"), Ok(0x7bff));
    assert_eq!(
        scale16(fmt, 65_536.0, 3, "d"),
        Err("q8_0: block 3: d 6.5536e4 is not representable in f16 (input too large)".into())
    );
    assert_eq!(
        scale16(fmt, f32::NAN, 3, "d"),
        Err("q8_0: block 3: d NaN is not representable in f16 (input too large)".into())
    );
}

/// GGUF reference `nearest_int`: `fval + 1.5 * 2^23`, then the low mantissa bits. Round half to even
/// for |v| <= 2^22 - 1.
#[inline]
pub fn nearest_int(v: f32) -> i32 {
    let s = add(v, 12_582_912.0);
    (s.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// `MAX(a, b)` as the C macro evaluates it: `a > b ? a : b`.
#[inline]
fn cmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

// ---- Q8_0 -----------------------------------------------------------------------------------

/// Q8_0 blocks of `row` (`quantize_row_q8_0_ref`): 34 bytes per 32 values.
/// `weights` are accepted and ignored, as in the GGUF reference (Q8_0 has no weighted path).
pub fn quantize_q8_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    if let Some(w) = weights.filter(|w| w.len() != row.len()) {
        return Err(format!("q8_0: {} weights for {} values", w.len(), row.len()));
    }
    let x = prepare(GgufFormat::Q8_0, row)?;
    let mut out = vec![0u8; x.len() / 32 * 34];
    quantize_q8_0_into(x, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

fn quantize_q8_0_into(x: &[f32], out: &mut OutBuf<'_>) -> Result<(), String> {
    for (b, blk) in x.as_chunks::<32>().0.iter().enumerate() {
        let amax = blk.iter().fold(0.0f32, |a, v| cmax(a, v.abs()));
        let d = div(amax, 127.0);
        let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
        out.extend(scale16(GgufFormat::Q8_0, d, b, "d")?.to_le_bytes());
        // |x * id| <= 127 (1 + 3 ulp) < 127.5, so the int8 never saturates
        out.extend(blk.iter().map(|&v| round(mul(v, id)) as i32 as u8));
    }
    Ok(())
}

// ---- Q5_0 -----------------------------------------------------------------------------------

/// Q5_0 blocks of `row`: 22 bytes per 32 values (f16 `d`, u32 `qh`, `qs[16]`).
/// `quantize_row_q5_0_ref` without weights. With weights, `quantize_row_q5_0_impl`, which
/// treats `row` as **one tensor row** (its `sigma2` is the row's mean square): quantise rows
/// one call at a time.
pub fn quantize_q5_0(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let fmt = GgufFormat::Q5_0;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 32 * 22];
    quantize_q5_0_into(x, qw, &mut out)?;
    Ok(out)
}

fn quantize_q5_0_into(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) -> Result<(), String> {
    let fmt = GgufFormat::Q5_0;
    let sigma2 = qw.map(|_| {
        let sum_x2 = x.iter().fold(0.0f32, |s, &v| fma(v, v, s));
        div(sum_x2, x.len() as f32)
    });
    for (b, (blk, dst)) in x.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<22>().0.iter_mut()).enumerate() {
        let mut q = [0u8; 32];
        let d = match (qw, sigma2) {
            (Some(qw), Some(sigma2)) => {
                let w: [f32; 32] = std::array::from_fn(|j| mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2))));
                let d = make_qx(blk, 16, Some(&w), &mut q);
                if d.is_nan() {
                    return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
                }
                d
            }
            _ => {
                let (mut amax, mut mx) = (0.0f32, 0.0f32);
                for &v in blk {
                    if amax < v.abs() {
                        amax = v.abs();
                        mx = v;
                    }
                }
                let d = div(mx, -16.0);
                let id = if d != 0.0 { div(1.0, d) } else { 0.0 };
                for (o, &v) in q.iter_mut().zip(blk) {
                    // (int8_t)(x*id + 16.5f): truncation toward zero; |x*id| <= 16 (1 + 3 ulp)
                    *o = ((add(mul(v, id), 16.5) as i32 as i8).min(31)) as u8;
                }
                d
            }
        };
        dst[0..2].copy_from_slice(&scale16(fmt, d, b, "d")?.to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            qh |= u32::from((q[j] & 0x10) >> 4) << j;
            qh |= u32::from((q[j + 16] & 0x10) >> 4) << (j + 16);
        }
        dst[2..6].copy_from_slice(&qh.to_le_bytes());
        for j in 0..16 {
            dst[6 + j] = (q[j] & 15) | ((q[j + 16] & 15) << 4);
        }
    }
    Ok(())
}

// ---- Q4_K -----------------------------------------------------------------------------------

/// GGUF reference `make_qkx2_quants` for `N` (`32` for Q4_K/Q5_K, `16` for Q2_K), `rdelta = 0.1`;
/// Q2_K passes `(3, -0.5, 15, true)` (L1 `|diff|`), Q4_K `(15, -1, 20, false)`, Q5_K `(31, -0.5, 15, false)`.
/// Writes `l_out[..N]`, returns `(scale, the_min)`.
pub(super) fn make_qkx2<const N: usize>(x: &[f32], w: &[f32; N], nmax: i32, rmin: f32, nstep: i32, use_mad: bool, l_out: &mut [u8]) -> (f32, f32) {
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = mul(sum_w, x[0]);
    for i in 1..N {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sum_w = add(sum_w, w[i]);
        sum_x = fma(w[i], x[i], sum_x);
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l_out[..N].fill(0);
        return (0.0, -min);
    }
    // `min` is updated by the search below, and later candidates use the updated value
    let quant = |iscale: f32, v: f32, min: f32| nearest_int(mul(iscale, sub(v, min))).clamp(0, nmax);
    let iscale = div(nmax as f32, sub(max, min));
    let mut scale = div(1.0, iscale);
    let mut best = 0.0f32;
    for i in 0..N {
        let l = quant(iscale, x[i], min);
        l_out[i] = l as u8;
        let diff = sub(fma(scale, l as f32, min), x[i]);
        let err_term = if use_mad { diff.abs() } else { mul(diff, diff) };
        best = fma(w[i], err_term, best);
    }
    let mut laux = [0u8; N];
    for is in 0..=nstep {
        let iscale = div(add(fma(is as f32, TENTH, rmin), nmax as f32), sub(max, min));
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..N {
            let l = quant(iscale, x[i], min);
            laux[i] = l as u8;
            let lf = l as f32;
            sum_l = fma(w[i], lf, sum_l);
            let t = mul(w[i], lf);
            sum_l2 = fma(t, lf, sum_l2);
            sum_xl = fma(t, x[i], sum_xl);
        }
        let dd = fma(sum_w, sum_l2, -mul(sum_l, sum_l));
        if dd > 0.0 {
            let mut this_scale = div(fma(sum_w, sum_xl, -mul(sum_x, sum_l)), dd);
            let mut this_min = div(fma(sum_l2, sum_x, -mul(sum_l, sum_xl)), dd);
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = div(sum_xl, sum_l2);
            }
            let mut cur = 0.0f32;
            for i in 0..N {
                let diff = sub(fma(this_scale, laux[i] as f32, this_min), x[i]);
                let err_term = if use_mad { diff.abs() } else { mul(diff, diff) };
                cur = fma(w[i], err_term, cur);
            }
            if cur < best {
                l_out[..N].copy_from_slice(&laux);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// Q4_K super-blocks of `row`: 144 bytes per 256 values. `quantize_row_q4_K_ref` without
/// weights, `quantize_row_q4_K_impl` with them (see [`quantize`]).
pub fn quantize_q4_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_q45_k(GgufFormat::Q4K, row, weights)
}

/// Q5_K super-blocks of `row`: 176 bytes per 256 values. `quantize_row_q5_K_ref` without
/// weights, `quantize_row_q5_K_impl` with them (see [`quantize`]).
pub fn quantize_q5_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    quantize_q45_k(GgufFormat::Q5K, row, weights)
}

/// Q4_K or Q5_K: the same algorithm with 4- or 5-bit quants (nmax 15 or 31).
fn quantize_q45_k(fmt: GgufFormat, row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / 256 * fmt.block_bytes()];
    quantize_q45_k_into(fmt, x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

fn quantize_q45_k_into(fmt: GgufFormat, x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    if let Some(qw) = qw {
        return quantize_q45_k_weighted(fmt, x, qw, out);
    }
    // make_qkx2's (nmax, rmin, nstep): Q4_K (15, -1, 20), Q5_K (31, -0.5, 15)
    let (nmax, rmin, nstep) = if fmt == GgufFormat::Q5K { (31, -0.5, 15) } else { (15, -1.0, 20) };
    for (b, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut big_l = [0u8; 256];
        let (mut scales, mut mins) = ([0.0f32; 8], [0.0f32; 8]);
        let (mut max_scale, mut max_min) = (0.0f32, 0.0f32);
        for j in 0..8 {
            let xs = &x[32 * j..32 * j + 32];
            let sum_x2 = xs.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)));
            let av_x = sqrt(div(sum_x2, 32.0));
            let w: [f32; 32] = std::array::from_fn(|l| add(av_x, xs[l].abs()));
            let (s, m) = make_qkx2(xs, &w, nmax, rmin, nstep, false, &mut big_l[32 * j..32 * j + 32]);
            if s.is_nan() || m.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            (scales[j], mins[j]) = (s, m);
            if s > max_scale {
                max_scale = s;
            }
            if m > max_min {
                max_min = m;
            }
        }
        let inv_scale = if max_scale > 0.0 { div(63.0, max_scale) } else { 0.0 };
        let inv_min = if max_min > 0.0 { div(63.0, max_min) } else { 0.0 };
        let mut sc = [0u8; 12];
        for j in 0..8 {
            let ls = (nearest_int(mul(inv_scale, scales[j])) as u8).min(63);
            let lm = (nearest_int(mul(inv_min, mins[j])) as u8).min(63);
            if j < 4 {
                sc[j] = ls;
                sc[j + 4] = lm;
            } else {
                sc[j + 4] = (ls & 0xf) | ((lm & 0xf) << 4);
                sc[j - 4] |= (ls >> 4) << 6;
                sc[j] |= (lm >> 4) << 6;
            }
        }
        let d = scale16(fmt, div(max_scale, 63.0), b, "d")?;
        let dmin = scale16(fmt, div(max_min, 63.0), b, "dmin")?;
        q45_k_final(x, d, dmin, &sc, nmax, &mut big_l); // a zero d*sc keeps make_qkx2's L
        q45_k_pack(fmt, d, dmin, &sc, &big_l, out);
    }
    Ok(())
}

/// The final Q4_K / Q5_K quants (0..=nmax) against the stored scales. A sub-block whose `d*sc`
/// is zero keeps the search's L, as the GGUF reference does (it does not reset L).
fn q45_k_final(x: &[f32; 256], d: u16, dmin: u16, sc: &[u8; 12], nmax: i32, big_l: &mut [u8; 256]) {
    for j in 0..8 {
        let (s6, m6) = crate::gguf::scale_min_k4(j, sc);
        let dj = mul(f16_to_f32(d), s6 as f32);
        if dj == 0.0 {
            continue;
        }
        let dm = mul(f16_to_f32(dmin), m6 as f32);
        for ii in 0..32 {
            big_l[32 * j + ii] = nearest_int(div(add(x[32 * j + ii], dm), dj)).clamp(0, nmax) as u8;
        }
    }
}

/// Append one block: d, dmin, the 12 scale bytes, then (Q5_K) `qh[32]` with the fifth bits,
/// then 128 bytes of low nibbles.
fn q45_k_pack(fmt: GgufFormat, d: u16, dmin: u16, sc: &[u8; 12], big_l: &[u8; 256], out: &mut OutBuf<'_>) {
    out.extend(d.to_le_bytes());
    out.extend(dmin.to_le_bytes());
    out.extend_from_slice(sc);
    if fmt == GgufFormat::Q5K {
        let mut qh = [0u8; 32];
        for c in 0..4 {
            for (j, h) in qh.iter_mut().enumerate() {
                if big_l[64 * c + j] > 15 {
                    *h |= 1 << (2 * c);
                }
                if big_l[64 * c + 32 + j] > 15 {
                    *h |= 2 << (2 * c);
                }
            }
        }
        out.extend(qh);
    }
    for c in 0..4 {
        out.extend((0..32).map(|l| (big_l[64 * c + l] & 15) | ((big_l[64 * c + 32 + l] & 15) << 4)));
    }
}

// ---- Q6_K -----------------------------------------------------------------------------------

/// GGUF reference `make_qx_quants` with rmse_type = 1 for n = x.len() <= 32 values: Q6_K (n 16,
/// nmax 32) and weighted Q5_0 (n 32, nmax 16). Weights `qw` if given (the imatrix path), else
/// w = x^2. Writes L (as l + nmax), returns the scale.
fn make_qx(x: &[f32], nmax: i32, qw: Option<&[f32]>, l_out: &mut [u8]) -> f32 {
    let (mut amax, mut mx) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            mx = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l_out.fill(0);
        return 0.0;
    }
    // one pass: L values (clamped to [-nmax, nmax - 1]) and the weighted sums, in i order from +0
    let pass = |iscale: f32| {
        let (mut sumlx, mut suml2) = (0.0f32, 0.0f32);
        let mut ls = [0i32; 32];
        for (i, &v) in x.iter().enumerate() {
            let l = nearest_int(mul(iscale, v)).clamp(-nmax, nmax - 1);
            ls[i] = l;
            let w = qw.map_or_else(|| mul(v, v), |q| q[i]);
            let lf = l as f32;
            sumlx = fma(mul(v, w), lf, sumlx);
            suml2 = fma(mul(w, lf), lf, suml2);
        }
        (ls, sumlx, suml2)
    };
    let store = |ls: &[i32; 32], l_out: &mut [u8]| {
        for (o, &l) in l_out.iter_mut().zip(ls) {
            *o = (l + nmax) as u8;
        }
    };
    let (ls, sumlx, suml2) = pass(div(-nmax as f32, mx));
    store(&ls, l_out);
    let mut scale = if suml2 != 0.0 { div(sumlx, suml2) } else { 0.0 };
    let mut best = mul(sumlx, scale);
    for is in -9i32..=9 {
        if is == 0 {
            continue;
        }
        let iscale = div(-fma(is as f32, TENTH, nmax as f32), mx);
        let (ls, sumlx, suml2) = pass(iscale);
        if suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2) {
            store(&ls, l_out);
            scale = div(sumlx, suml2);
            best = mul(sumlx, scale);
        }
    }
    scale
}

/// Q6_K super-blocks of `row`: 210 bytes per 256 values. `quantize_row_q6_K_ref` without
/// weights, `quantize_row_q6_K_impl` with them (see [`quantize`]).
pub fn quantize_q6_k(row: &[f32], weights: Option<&[f32]>) -> Result<Vec<u8>, String> {
    const Q6K_BLOCK_ELEMS: usize = GgufFormat::Q6K.block_elems();
    const Q6K_BLOCK_BYTES: usize = GgufFormat::Q6K.block_bytes();

    let fmt = GgufFormat::Q6K;
    let qw = prepare_weights(fmt, row, weights)?;
    let x = prepare(fmt, row)?;
    let mut out = vec![0u8; x.len() / Q6K_BLOCK_ELEMS * Q6K_BLOCK_BYTES];
    quantize_q6_k_into(x, qw, &mut OutBuf::new(&mut out))?;
    Ok(out)
}

fn quantize_q6_k_into(x: &[f32], qw: Option<&[f32]>, out: &mut OutBuf<'_>) -> Result<(), String> {
    const Q6K_BLOCK_ELEMS: usize = GgufFormat::Q6K.block_elems();
    const Q6K_BLOCK_BYTES: usize = GgufFormat::Q6K.block_bytes();

    let fmt = GgufFormat::Q6K;
    for (b, x) in x.as_chunks::<Q6K_BLOCK_ELEMS>().0.iter().enumerate() {
        let qw = qw.as_ref().map(|q| &q[Q6K_BLOCK_ELEMS * b..Q6K_BLOCK_ELEMS * (b + 1)]);
        let mut big_l = [0u8; Q6K_BLOCK_ELEMS];
        let mut scales = [0.0f32; 16];
        let (mut max_scale, mut max_abs) = (0.0f32, 0.0f32);
        for ib in 0..16 {
            let s = make_qx(&x[16 * ib..16 * ib + 16], 32, qw.map(|q| &q[16 * ib..16 * ib + 16]), &mut big_l[16 * ib..16 * ib + 16]);
            if s.is_nan() {
                return Err(format!("{}: block {b}: the scale search overflowed (input too large)", fmt.name()));
            }
            scales[ib] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
                max_scale = s;
            }
        }
        if max_abs < GROUP_MAX_EPS {
            out.extend([0u8; Q6K_BLOCK_BYTES]); // memset 0, d = f16(0) = 0
            continue;
        }
        let iscale = div(-128.0, max_scale);
        let d = scale16(fmt, div(1.0, iscale), b, "d")?;
        let sc: [i8; 16] = std::array::from_fn(|ib| nearest_int(mul(iscale, scales[ib])).min(127) as i8);
        for j in 0..16 {
            let dj = mul(f16_to_f32(d), sc[j] as f32);
            if dj == 0.0 {
                continue; // keeps make_qx's L, as the GGUF reference does
            }
            for ii in 0..16 {
                big_l[16 * j + ii] = (nearest_int(div(x[16 * j + ii], dj)).clamp(-32, 31) + 32) as u8;
            }
        }
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for h in 0..2 {
            let lh = &big_l[128 * h..];
            for l in 0..32 {
                let q = |t: usize| lh[32 * t + l];
                ql[64 * h + l] = (q(0) & 0xf) | ((q(2) & 0xf) << 4);
                ql[64 * h + 32 + l] = (q(1) & 0xf) | ((q(3) & 0xf) << 4);
                qh[32 * h + l] = (q(0) >> 4) | ((q(1) >> 4) << 2) | ((q(2) >> 4) << 4) | ((q(3) >> 4) << 6);
            }
        }
        out.extend(ql);
        out.extend(qh);
        out.extend(sc.map(|s| s as u8));
        out.extend(d.to_le_bytes());
    }
    Ok(())
}
