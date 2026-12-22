//! Bit-level float utilities: canonical NaN, f16/bf16 conversions (round-to-nearest-even).

/// The single NaN pattern every kernel stores (FP contract rule: NaN outputs are canonicalised).
pub const CANONICAL_NAN_F32: u32 = 0x7fc0_0000;
pub const CANONICAL_NAN_F16: u16 = 0x7e00;
pub const CANONICAL_NAN_BF16: u16 = 0x7fc0;

#[inline]
pub fn canon(x: f32) -> f32 {
    if x.is_nan() { f32::from_bits(CANONICAL_NAN_F32) } else { x }
}

/// Exact widening f16 -> f32 (NaN canonicalised).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal f16: value = m * 2^-24, a normal f32 (>= 2^-24), so the product is
            // exact. `m as f32` is an exact integer conversion (m < 1024).
            let v = crate::ops::mul(m as f32, f32::from_bits(0x3380_0000)); // 2^-24
            return if sign != 0 { -v } else { v };
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => CANONICAL_NAN_F32,
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// f32 -> f16, round-to-nearest-even, overflow to inf, NaN -> canonical.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let ab = b & 0x7fff_ffff;
    if ab > 0x7f80_0000 {
        return CANONICAL_NAN_F16;
    }
    if ab >= 0x4780_0000 {
        // |x| >= 65536 (> max-half rounding boundary) -> inf; covers inf itself
        return sign | 0x7c00;
    }
    let exp = (ab >> 23) as i32 - 127;
    if exp >= -14 {
        // normal half range (may round up into inf)
        let man = ab & 0x7f_ffff;
        let mut h = (((exp + 15) as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1; // carry may propagate into exponent / inf: correct behaviour
        }
        return sign | h as u16;
    }
    if exp < -25 {
        return sign; // rounds to zero (|x| < 2^-25 is below half of min subnormal)
    }
    // subnormal half: value = round(|x| * 2^24) as integer mantissa
    let man = (ab & 0x7f_ffff) | 0x80_0000; // implicit bit
    let shift = (-exp - 14 + 13) as u32; // total right shift so that result is in units of 2^-24
    let q = man >> shift;
    let rem = man & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    let mut h = q;
    if rem > half || (rem == half && (q & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Exact widening bf16 -> f32 (NaN canonicalised).
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    canon(f32::from_bits((h as u32) << 16))
}

/// Exact widening OCP FP8 E4M3FN (`GGML_TYPE_F8_E4M3`, bias 7, no infinities; `0x7f`/`0xff` -> canonical NaN) -> f32.
#[inline]
pub fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = u32::from(b >> 7) << 31;
    let exp = u32::from((b >> 3) & 0x0f);
    let man = u32::from(b & 0x07);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        (0, m) => {
            // subnormal E4M3: (-1)^s * m * 2^-9, exact normal f32 (`2^-9` = 0x3b00_0000).
            let v = crate::ops::mul(m as f32, f32::from_bits(0x3b00_0000));
            if sign != 0 { -v } else { v }
        }
        (0x0f, 0x07) => f32::from_bits(CANONICAL_NAN_F32),
        (e, m) => f32::from_bits(sign | ((e + 120) << 23) | (m << 20)),
    }
}

/// f32 -> bf16, round-to-nearest-even, NaN -> canonical.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return CANONICAL_NAN_BF16;
    }
    let lsb = (b >> 16) & 1;
    ((b + 0x7fff + lsb) >> 16) as u16
}

/// Distance in ULPs between two finite f32 values of possibly different sign.
pub fn ulp_diff(a: f32, b: f32) -> u64 {
    fn key(x: f32) -> i64 {
        let b = x.to_bits() as i32 as i64;
        if b < 0 { i32::MIN as i64 - b } else { b }
    }
    (key(a) - key(b)).unsigned_abs()
}

/// Flush a subnormal to a same-signed zero (models Apple GPU f32 FTZ/DAZ).
#[inline]
pub fn flush(x: f32) -> f32 {
    if x.is_subnormal() { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_exhaustive() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            let back = f32_to_f16(f);
            if f.is_nan() {
                assert_eq!(back, CANONICAL_NAN_F16);
            } else {
                assert_eq!(back, h, "h={h:#06x} f={f:e}");
            }
        }
    }

    #[test]
    fn f16_rounding_ties() {
        // 1 + 2^-11 is exactly halfway between 1.0 and next half: ties to even (1.0)
        assert_eq!(f32_to_f16(1.0 + f32::from_bits(0x3a00_0000)), 0x3c00);
        // 65520 is the overflow tie point: rounds to inf (even), 65519 -> max finite
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(65519.0), 0x7bff);
        // halfway between 0 and min subnormal (2^-25) ties to 0
        assert_eq!(f32_to_f16(f32::from_bits(0x3300_0000)), 0);
        assert_eq!(f32_to_f16(f32::from_bits(0x3300_0001)), 1);
    }

    #[test]
    fn bf16_roundtrip_exhaustive() {
        for h in 0..=u16::MAX {
            let f = bf16_to_f32(h);
            let back = f32_to_bf16(f);
            if f.is_nan() {
                assert_eq!(back, CANONICAL_NAN_BF16);
            } else {
                assert_eq!(back, h);
            }
        }
    }

    #[test]
    fn f8_e4m3_widening_exhaustive() {
        assert_eq!(f8_e4m3_to_f32(0x00).to_bits(), 0x0000_0000);
        assert_eq!(f8_e4m3_to_f32(0x80).to_bits(), 0x8000_0000);
        assert_eq!(f8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(f8_e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(f8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8_e4m3_to_f32(0xb8), -1.0);
        assert_eq!(f8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(f8_e4m3_to_f32(0xfe), -448.0);
        assert_eq!(f8_e4m3_to_f32(0x7f).to_bits(), CANONICAL_NAN_F32);
        assert_eq!(f8_e4m3_to_f32(0xff).to_bits(), CANONICAL_NAN_F32);
        for b in 0..=u8::MAX {
            let got = f8_e4m3_to_f32(b).to_bits();
            let sign = u32::from(b >> 7);
            let exp = u32::from((b >> 3) & 0x0f);
            let man = u32::from(b & 0x07);
            let want = if exp == 15 && man == 7 {
                CANONICAL_NAN_F32
            } else if exp == 0 && man == 0 {
                sign << 31
            } else if exp == 0 {
                let mag = (man as f32) * (1.0 / 512.0);
                (if sign == 1 { -mag } else { mag }).to_bits()
            } else {
                (sign << 31) | ((exp + 120) << 23) | (man << 20)
            };
            assert_eq!(got, want, "f8_e4m3_to_f32({b:#04x}): got {got:#010x} != want {want:#010x}");
        }
    }
}
