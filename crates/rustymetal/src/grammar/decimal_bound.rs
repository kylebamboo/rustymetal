//! Classify exact decimal bounds from grammar-checked JSON number text.

pub(super) enum ExactDecimalBound {
    Int(i64),
    Frac { floor: i64, ceil: i64 },
    OutOfRange,
}

/// Use constant storage and linear time in the length of the number text.
pub(super) fn parse_exact_decimal(raw: &str, max_abs_exclusive: u64) -> ExactDecimalBound {
    let negative = raw.starts_with('-');
    let unsigned = raw.strip_prefix('-').unwrap_or(raw);
    let (mantissa, exponent) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = whole.bytes().chain(fraction.bytes());
    let Some(first) = digits.clone().position(|digit| digit != b'0') else {
        return ExactDecimalBound::Int(0);
    };

    // An exponent outside i128 overwhelms any shift from the mantissa's length.
    let exponent = exponent.parse::<i128>().unwrap_or_else(|_| {
        if exponent.starts_with('-') {
            i128::MIN
        } else {
            i128::MAX
        }
    });
    let integer_digits = exponent.saturating_add(whole.len() as i128 - first as i128);
    if integer_digits <= 0 {
        return if negative {
            ExactDecimalBound::Frac { floor: -1, ceil: 0 }
        } else {
            ExactDecimalBound::Frac { floor: 0, ceil: 1 }
        };
    }
    if integer_digits > 19 {
        return ExactDecimalBound::OutOfRange;
    }

    // A u64 holds all 19-digit magnitudes. A positive shift can supply implicit zeros.
    let mut significant = digits.skip(first);
    let mut magnitude = 0u64;
    for _ in 0..integer_digits {
        magnitude = 10 * magnitude + u64::from(significant.next().unwrap_or(b'0') - b'0');
    }
    if magnitude >= max_abs_exclusive {
        return ExactDecimalBound::OutOfRange;
    }

    let magnitude = i128::from(magnitude);
    let signed = if negative { -magnitude } else { magnitude };
    let Ok(integer) = i64::try_from(signed) else {
        return ExactDecimalBound::OutOfRange;
    };
    // Only nonzero digits after the shifted point make the value fractional.
    if !significant.any(|digit| digit != b'0') {
        return ExactDecimalBound::Int(integer);
    }
    let floor = if negative {
        integer.checked_sub(1)
    } else {
        Some(integer)
    };
    let ceil = if negative {
        Some(integer)
    } else {
        integer.checked_add(1)
    };
    match (floor, ceil) {
        (Some(floor), Some(ceil)) => ExactDecimalBound::Frac { floor, ceil },
        _ => ExactDecimalBound::OutOfRange,
    }
}
