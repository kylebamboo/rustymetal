//! Exact software IEEE-754 binary16 (FP16) arithmetic backed by signed `i128` dyadics.
//!
//! Models single-round binary16 round-to-nearest-even (RNE) with gradual underflow
//! (subnormals preserved), exact signed-zero rules, overflow to signed infinity, and
//! canonical NaN (`0x7e00`). Never widens through `f32` (which double-rounds FMA on
//! witnesses such as `(0x2401, 0x27fe, 0x3c01)`). Contract: `docs/FP_CONTRACT_EXL3.md`.

use crate::fp::CANONICAL_NAN_F16;

const SIGN_MASK: u16 = 0x8000;
const EXP_MASK: u16 = 0x7c00;
const FRAC_MASK: u16 = 0x03ff;
const INF_MAG: u16 = 0x7c00;

/// Returns `true` iff `h` is a finite IEEE-754 binary16 bit pattern (normal, subnormal, or `±0.0`).
#[inline]
pub(crate) const fn is_finite_f16(h: u16) -> bool {
    (h & EXP_MASK) != EXP_MASK
}

/// Returns `true` iff `h` is a binary16 NaN (quiet or signaling, either sign).
#[inline]
pub(crate) const fn is_nan_f16(h: u16) -> bool {
    (h & EXP_MASK) == EXP_MASK && (h & FRAC_MASK) != 0
}

/// Returns `true` iff `h` is `+Inf` or `-Inf`.
#[inline]
const fn is_inf_f16(h: u16) -> bool {
    (h & 0x7fff) == INF_MAG
}

/// Returns `true` iff `h` is `+0.0` or `-0.0`.
#[inline]
const fn is_zero_f16(h: u16) -> bool {
    (h & 0x7fff) == 0
}

/// Decode a finite binary16 value into exact signed integer units of `2^-24` (`n(h) = h * 2^24`).
///
/// Magnitude is strictly `< 2^40` (max finite `65504 * 2^24 = 2047 << 29`).
#[inline]
const fn decode_dyadic_24(h: u16) -> i128 {
    let e = (h >> 10) & 0x1f;
    let f = (h & FRAC_MASK) as i128;
    let mag = if e == 0 { f } else { (1024 + f) << (e - 1) };
    if (h & SIGN_MASK) != 0 { -mag } else { mag }
}

/// Round a non-zero signed integer in units of `2^-48` once to IEEE-754 binary16 RNE.
///
/// Caller guarantees `acc != 0`. Preserves gradual underflow (subnormals), exact sign of tiny
/// rounded underflows to `±0.0`, ties-to-even at every binade including the subnormal/normal
/// transition (`0x03ff` -> `0x0400`) and the `65520.0` overflow tie (`0x7bff` -> `0x7c00`).
#[inline]
const fn round_dyadic_48(acc: i128) -> u16 {
    let sign = if acc < 0 { SIGN_MASK } else { 0 };
    let mag = acc.unsigned_abs();
    let p = 127 - mag.leading_zeros();
    // Anything >= 2^64 units of 2^-48 is >= 2^16 = 65536, strictly past max finite + half-ULP.
    if p >= 64 {
        return sign | INF_MAG;
    }
    let shift = if p > 34 { p - 10 } else { 24 };
    let mut q = mag >> shift;
    let rem = mag & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q += 1;
    }
    if shift == 24 {
        if q < 1024 {
            return sign | (q as u16);
        }
        // Carry from max subnormal (1023 -> 1024) or min normal in [1024, 2048).
        if q < 2048 {
            return sign | (1u16 << 10) | ((q - 1024) as u16);
        }
        // Carry from 2047 -> 2048 advances to exponent field 2.
        return sign | (2u16 << 10);
    }
    let mut exp = shift - 23;
    if q == 2048 {
        q = 1024;
        exp += 1;
    }
    if exp >= 31 {
        return sign | INF_MAG;
    }
    sign | ((exp as u16) << 10) | ((q - 1024) as u16)
}

/// IEEE-754 binary16 addition (`a + b`), round-to-nearest-even, canonical NaN (`0x7e00`).
#[inline]
pub(crate) const fn f16_add_rn(a: u16, b: u16) -> u16 {
    if is_nan_f16(a) || is_nan_f16(b) {
        return CANONICAL_NAN_F16;
    }
    if is_inf_f16(a) {
        if is_inf_f16(b) && ((a ^ b) & SIGN_MASK) != 0 {
            return CANONICAL_NAN_F16;
        }
        return a;
    }
    if is_inf_f16(b) {
        return b;
    }
    let sum = (decode_dyadic_24(a) + decode_dyadic_24(b)) << 24;
    if sum == 0 {
        if a == SIGN_MASK && b == SIGN_MASK {
            return SIGN_MASK;
        }
        return 0;
    }
    round_dyadic_48(sum)
}

/// IEEE-754 binary16 subtraction (`a - b`), round-to-nearest-even, canonical NaN (`0x7e00`).
#[inline]
pub(crate) const fn f16_sub_rn(a: u16, b: u16) -> u16 {
    f16_add_rn(a, b ^ SIGN_MASK)
}

/// IEEE-754 binary16 multiplication (`a * b`), round-to-nearest-even, canonical NaN (`0x7e00`).
#[inline]
pub(crate) const fn f16_mul_rn(a: u16, b: u16) -> u16 {
    if is_nan_f16(a) || is_nan_f16(b) {
        return CANONICAL_NAN_F16;
    }
    let sign = (a ^ b) & SIGN_MASK;
    if is_inf_f16(a) || is_inf_f16(b) {
        if is_zero_f16(a) || is_zero_f16(b) {
            return CANONICAL_NAN_F16;
        }
        return sign | INF_MAG;
    }
    if is_zero_f16(a) || is_zero_f16(b) {
        return sign;
    }
    let prod = decode_dyadic_24(a) * decode_dyadic_24(b);
    round_dyadic_48(prod)
}

/// IEEE-754 binary16 fused multiply-add (`fma(a, b, c)`), single rounding, canonical NaN (`0x7e00`).
#[inline]
pub(crate) const fn f16_fma_rn(a: u16, b: u16, c: u16) -> u16 {
    if is_nan_f16(a) || is_nan_f16(b) || is_nan_f16(c) {
        return CANONICAL_NAN_F16;
    }
    let p_sign = (a ^ b) & SIGN_MASK;
    if is_inf_f16(a) || is_inf_f16(b) {
        if is_zero_f16(a) || is_zero_f16(b) {
            return CANONICAL_NAN_F16;
        }
        if is_inf_f16(c) && (c & SIGN_MASK) != p_sign {
            return CANONICAL_NAN_F16;
        }
        return p_sign | INF_MAG;
    }
    if is_inf_f16(c) {
        return c;
    }
    let prod = decode_dyadic_24(a) * decode_dyadic_24(b);
    let acc = prod + (decode_dyadic_24(c) << 24);
    if acc == 0 {
        if prod == 0 && p_sign == SIGN_MASK && c == SIGN_MASK {
            return SIGN_MASK;
        }
        return 0;
    }
    round_dyadic_48(acc)
}

/// Exact integer-to-binary16 bit conversion for integers with `|v| <= 2048` (all representable
/// without rounding in binary16). Used for EXL2 centered codes (`-128..=127`) and squared
/// scale nibbles (`1..=256`).
#[inline]
pub(crate) const fn i16_to_f16_exact(v: i16) -> u16 {
    if v == 0 {
        return 0;
    }
    let sign = if v < 0 { SIGN_MASK } else { 0 };
    let mag = v.unsigned_abs();
    let p = 15 - mag.leading_zeros();
    let exp = (p + 15) as u16;
    let frac = if p <= 10 {
        ((mag as u32) << (10 - p)) & 0x3ff
    } else {
        ((mag as u32) >> (p - 10)) & 0x3ff
    };
    sign | (exp << 10) | (frac as u16)
}
