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
