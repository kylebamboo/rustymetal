//! NaN- and length-mismatch-safe floating-point test assertions (`std` only, 0 `unwrap`/`unsafe`).

/// Maximum `|got[i] - want[i]|` across two equal-length `f32` slices.
///
/// Panics at the caller's line if `got.len() != want.len()` (preventing silent `.zip()`
/// truncation) or if any input element or difference is `NaN` or `±Inf`.
#[track_caller]
#[must_use]
pub fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(
        got.len(),
        want.len(),
        "max_abs_diff length mismatch: got.len()={} != want.len()={}",
        got.len(),
        want.len()
    );
    let mut max_d = 0.0_f32;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "non-finite f32 at index {i}/{}: got={g}, want={w}",
            got.len()
        );
        let d = (g - w).abs();
        assert!(
            d.is_finite(),
            "f32 diff overflowed to non-finite at index {i}/{}: got={g}, want={w}, diff={d}",
            got.len()
        );
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Asserts every element in `got` and `want` is finite, lengths match, and `max |got - want| <= tol`.
#[track_caller]
pub fn assert_max_diff_le(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert!(tol.is_finite() && tol >= 0.0, "{ctx}: invalid tolerance tol={tol}");
    assert_eq!(
        got.len(),
        want.len(),
        "{ctx}: length mismatch got.len()={} != want.len()={}",
        got.len(),
        want.len()
    );
    let mut max_d = 0.0_f32;
    let mut worst = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{ctx}: non-finite f32 at index {i}/{}: got={g}, want={w}",
            got.len()
        );
        let d = (g - w).abs();
        assert!(
            d.is_finite(),
            "{ctx}: f32 diff overflow at index {i}/{}: got={g}, want={w}",
            got.len()
        );
        if d > max_d {
            max_d = d;
            worst = i;
        }
    }
    assert!(
        max_d <= tol,
        "{ctx}: max_abs_diff={max_d} > tol={tol} at index {worst}/{} (got={}, want={})",
        got.len(),
        got[worst],
        want[worst]
    );
}

/// `f64` counterpart to [`max_abs_diff`] (for T0 WSP / reference checks).
#[track_caller]
#[must_use]
pub fn max_abs_diff_f64(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(
        got.len(),
        want.len(),
        "max_abs_diff_f64 length mismatch: got.len()={} != want.len()={}",
        got.len(),
        want.len()
    );
    let mut max_d = 0.0_f64;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "non-finite f64 at index {i}/{}: got={g}, want={w}",
            got.len()
        );
        let d = (g - w).abs();
        assert!(
            d.is_finite(),
            "f64 diff overflowed to non-finite at index {i}/{}: got={g}, want={w}, diff={d}",
            got.len()
        );
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Asserts every value yielded by `iter` is finite and returns `max(0.0, max_item)` (for custom
/// per-element error metrics such as relative or ULP error iterators).
#[track_caller]
#[must_use]
pub fn max_finite_f32<I: IntoIterator<Item = f32>>(iter: I) -> f32 {
    let mut max_v = 0.0_f32;
    for (i, v) in iter.into_iter().enumerate() {
        assert!(v.is_finite(), "non-finite f32 value at iterator item {i}: {v}");
        if v > max_v {
            max_v = v;
        }
    }
    max_v
}

#[track_caller]
#[must_use]
pub fn max_finite_f64<I: IntoIterator<Item = f64>>(iter: I) -> f64 {
    let mut max_v = 0.0_f64;
    for (i, v) in iter.into_iter().enumerate() {
        assert!(v.is_finite(), "non-finite f64 value at iterator item {i}: {v}");
        if v > max_v {
            max_v = v;
        }
    }
    max_v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_and_empty_inputs_succeed() {
        assert_eq!(max_abs_diff(&[], &[]), 0.0);
        assert_eq!(max_abs_diff(&[1.0, -2.5, 3.0], &[1.25, -2.0, 3.0]), 0.5);
        assert_max_diff_le(&[], &[], 0.0, "empty");
        assert_max_diff_le(&[1.0, -2.5], &[1.25, -2.0], 0.5, "exact-tol");
        assert_eq!(max_abs_diff_f64(&[], &[]), 0.0);
        assert_eq!(max_abs_diff_f64(&[1.0, -2.5], &[1.25, -2.0]), 0.5);
        assert_eq!(max_finite_f32(std::iter::empty()), 0.0);
        assert_eq!(max_finite_f32([-3.0_f32, -1.0]), 0.0);
        assert_eq!(max_finite_f32([-3.0_f32, 2.5, 1.0]), 2.5);
        assert_eq!(max_finite_f64(std::iter::empty()), 0.0);
        assert_eq!(max_finite_f64([-3.0_f64, -1.0]), 0.0);
        assert_eq!(max_finite_f64([-3.0_f64, 2.5, 1.0]), 2.5);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn max_abs_diff_rejects_length_mismatch() {
        let _ = max_abs_diff(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn assert_max_diff_le_rejects_length_mismatch() {
        assert_max_diff_le(&[1.0], &[1.0, 2.0], 1.0, "len");
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn max_abs_diff_f64_rejects_length_mismatch() {
        let _ = max_abs_diff_f64(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn max_abs_diff_rejects_nan_in_got() {
        let _ = max_abs_diff(&[f32::NAN], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn max_abs_diff_rejects_nan_in_want() {
        let _ = max_abs_diff(&[0.0], &[f32::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_max_diff_le_rejects_nan_in_got() {
        assert_max_diff_le(&[f32::NAN], &[0.0], 1.0, "got-nan");
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_max_diff_le_rejects_nan_in_want() {
        assert_max_diff_le(&[0.0], &[f32::NAN], 1.0, "want-nan");
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn max_abs_diff_f64_rejects_nan_in_got() {
        let _ = max_abs_diff_f64(&[f64::NAN], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn max_abs_diff_f64_rejects_nan_in_want() {
        let _ = max_abs_diff_f64(&[0.0], &[f64::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn max_abs_diff_rejects_infinity() {
        let _ = max_abs_diff(&[f32::INFINITY], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_max_diff_le_rejects_neg_infinity() {
        assert_max_diff_le(&[0.0], &[f32::NEG_INFINITY], 1.0, "neg-inf");
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn max_abs_diff_f64_rejects_infinity() {
        let _ = max_abs_diff_f64(&[0.0], &[f64::INFINITY]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn max_finite_f32_rejects_nan_and_inf() {
        let _ = max_finite_f32([1.0_f32, f32::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn max_finite_f32_rejects_inf() {
        let _ = max_finite_f32([1.0_f32, f32::INFINITY]);
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn max_finite_f64_rejects_nan() {
        let _ = max_finite_f64([1.0_f64, f64::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn max_finite_f64_rejects_neg_inf() {
        let _ = max_finite_f64([1.0_f64, f64::NEG_INFINITY]);
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn max_abs_diff_rejects_subtraction_overflow() {
        let _ = max_abs_diff(&[f32::MAX], &[-f32::MAX]);
    }

    #[test]
    #[should_panic(expected = "diff overflow")]
    fn assert_max_diff_le_rejects_subtraction_overflow() {
        assert_max_diff_le(&[f32::MAX], &[-f32::MAX], f32::MAX, "overflow");
    }

    #[test]
    #[should_panic(expected = "overflowed")]
    fn max_abs_diff_f64_rejects_subtraction_overflow() {
        let _ = max_abs_diff_f64(&[f64::MAX], &[-f64::MAX]);
    }

    #[test]
    #[should_panic(expected = "max_abs_diff=")]
    fn assert_max_diff_le_rejects_over_tolerance() {
        assert_max_diff_le(&[1.0, 2.0], &[1.0, 2.5], 0.25, "over-tol");
    }

    #[test]
    #[should_panic(expected = "invalid tolerance")]
    fn assert_max_diff_le_rejects_negative_tolerance() {
        assert_max_diff_le(&[1.0], &[1.0], -1e-6, "neg-tol");
    }

    #[test]
    #[should_panic(expected = "invalid tolerance")]
    fn assert_max_diff_le_rejects_nan_tolerance() {
        assert_max_diff_le(&[1.0], &[1.0], f32::NAN, "nan-tol");
    }

    #[test]
    #[should_panic(expected = "invalid tolerance")]
    fn assert_max_diff_le_rejects_inf_tolerance() {
        assert_max_diff_le(&[1.0], &[1.0], f32::INFINITY, "inf-tol");
    }
}
