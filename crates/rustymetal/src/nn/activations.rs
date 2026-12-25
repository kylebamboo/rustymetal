//! Shared M3 element-wise activations (`erf_f32`, `gelu_erf_f32`, `apply_gelu`) and unbiased
//! bidirectional attention (`bidirectional_attention_unbiased`) used by both `vision` (`M3`) and
//! `bert` (`M4`) without introducing upward module edges.

use crate::{Array, AttnMask, BinaryOp, CompareOp, Dtype, Error, ExecMode, Result};

/// GELU variant shared by bidirectional encoders and vision projectors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum GeluVariant {
    Erf,
    Tanh,
}

/// Owned 2-region `F32` `erf(z)` graph (`|err| <= 1.8e-7`, `<= 3` ULP everywhere):
/// - `|z| <= 1`: degree-5 Chebyshev odd polynomial `z * P(z^2)` (avoids `1 - exp(-z^2)` cancellation
///   near `0` and preserves `erf(±0.0) = ±0.0`),
/// - `1 < |z| < 4`: Abramowitz & Stegun 7.1.26 `sign(z) * (1 - poly(t) * exp(-z^2))`,
/// - `|z| >= 4`: `±1.0` (`1 - erfc(|z|) == 1.0_f32` to 0 ULP).
///
/// Built solely from Tier-2 elementwise ops so `GPU == CPU` is 0-ULP bit-exact.
#[allow(clippy::approx_constant)]
pub(crate) fn erf_f32(z: &Array) -> Result<Array> {
    if z.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("erf_f32 expects F32, got {:?}", z.dtype())));
    }
    let dev = z.device();
    let sc = |v: f32| Array::scalar(v, dev);
    let one = sc(1.0)?;
    let four = sc(4.0)?;
    let a = z.try_abs()?;
    let a_clamped = a.try_minimum(&four)?;
    let u = a_clamped.try_binary(&a_clamped, BinaryOp::Mul)?;

    let p = sc(-0.000_564_806)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.004_921_762)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.026_715_055)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(0.112_803_17)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let p = sc(-0.376_123_43)?.try_binary(&p, BinaryOp::Add)?.try_binary(&u, BinaryOp::Mul)?;
    let small = z.try_binary(&sc(1.128_379_1)?.try_binary(&p, BinaryOp::Add)?, BinaryOp::Mul)?;

    let t = one.try_binary(
        &one.try_binary(&sc(0.327_591_1)?.try_binary(&a, BinaryOp::Mul)?, BinaryOp::Add)?,
        BinaryOp::Div,
    )?;
    let h = sc(1.061_405_4)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-1.453_152)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(1.421_413_7)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let h = sc(-0.284_496_74)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let poly = sc(0.254_829_6)?.try_binary(&h, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    let exp_neg_u = u.try_neg()?.try_exp()?;
    let mag_raw = one.try_binary(&poly.try_binary(&exp_neg_u, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let mag = Array::try_where(&a.try_compare(&four, CompareOp::Ge)?, &one, &mag_raw)?;
    let zero = sc(0.0)?;
    let tail = Array::try_where(&z.try_compare(&zero, CompareOp::Lt)?, &mag.try_neg()?, &mag)?;

    Array::try_where(&a.try_compare(&one, CompareOp::Le)?, &small, &tail)
}

/// Owned `F32` exact-`erf` GELU: `(0.5 * x) * (1 + erf(x * (1 / sqrt(2))))`, returning `+0.0`
/// for `x <= -10.0`.
pub(crate) fn gelu_erf_f32(x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("gelu_erf_f32 expects F32, got {:?}", x.dtype())));
    }
    let dev = x.device();
    let half_x = Array::scalar(0.5, dev)?.try_binary(x, BinaryOp::Mul)?;
    let z = x.try_binary(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2, dev)?, BinaryOp::Mul)?;
    let one_plus = Array::scalar(1.0, dev)?.try_binary(&erf_f32(&z)?, BinaryOp::Add)?;
    let raw = half_x.try_binary(&one_plus, BinaryOp::Mul)?;
    let neg_ten = Array::scalar(-10.0, dev)?;
    let zero = Array::scalar(0.0, dev)?;
    Array::try_where(&x.try_compare(&neg_ten, CompareOp::Le)?, &zero, &raw)
}

/// Apply `GeluVariant::Erf` or `GeluVariant::Tanh` in `F32`, casting back once when `x` is not F32.
pub(crate) fn apply_gelu_variant(x: &Array, kind: GeluVariant) -> Result<Array> {
    let h32 = if x.dtype() == Dtype::F32 { x.clone() } else { x.try_astype(Dtype::F32)? };
    let act32 = match kind {
        GeluVariant::Erf => gelu_erf_f32(&h32)?,
        GeluVariant::Tanh => crate::gemma4::gelu_tanh_f32(&h32)?,
    };
    if x.dtype() == Dtype::F32 { Ok(act32) } else { act32.try_astype(x.dtype()) }
}

/// Unbiased bidirectional attention: Tier-1 `try_fast_flash_attention` under `ExecMode::Fast`
/// (with deterministic T2 `flash::encode_gpu` fallback for `D not in {64,128,256,512}` such as
/// `D = 72`), or Tier-2 `0-ULP` `try_attention` under `ExecMode::Exact`.
pub(crate) fn bidirectional_attention_unbiased(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: AttnMask,
    exec_mode: ExecMode,
) -> Result<Array> {
    if exec_mode == ExecMode::Fast {
        Array::try_fast_flash_attention(q, k, v, scale, mask)
    } else {
        Array::try_attention(q, k, v, scale, mask)
    }
}

/// Exact causal attention over an unpadded batch, with a local key window.
pub(crate) fn causal_window_attention(q: &Array, k: &Array, v: &Array, scale: f32, window: u32) -> Result<Array> {
    Array::try_attention(q, k, v, scale, AttnMask::Causal { offset: 0, window })
}
