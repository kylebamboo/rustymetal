//! Shared Manifold-Constrained Hyper-Connections (mHC):
//! - [`sinkhorn_knopp`] / [`sinkhorn_knopp_with_eps`]: Sinkhorn-Knopp projection of `[..., n, n]`
//!   raw mixing logits onto the Birkhoff polytope of doubly stochastic matrices in `f32` (`0-ULP`
//!   GPU == CPU, per-row max shift `m_row = max_axes(x, [-1], keep)` with no artificial FTZ clamp).
//! - [`mhc_pre_mix`]: pre-sublayer `n`-stream aggregation `h_pre @ x_streams`.
//! - [`mhc_post_mix`]: post-sublayer doubly-stochastic residual update `H_res @ x_l + H_post * sub_out`.

pub(crate) mod fast;

use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Default Sinkhorn-Knopp normalization iterations (DeepSeek mHC uses 20).
pub const MHC_DEFAULT_SINKHORN_ITERS: usize = 20;
/// Default Sinkhorn-Knopp denominator floor (`1e-20_f32`).
pub const MHC_DEFAULT_EPS: f32 = 1e-20;

/// Project raw mixing logits `[..., n, n]` onto the Birkhoff polytope of doubly stochastic
/// matrices via `iters` alternating row/column normalizations with [`MHC_DEFAULT_EPS`] (`0-ULP`
/// GPU == CPU).
pub fn sinkhorn_knopp(logits: &Array, iters: usize) -> Result<Array> {
    sinkhorn_knopp_with_eps(logits, iters, MHC_DEFAULT_EPS)
}

/// Project raw mixing logits `[..., n, n]` onto the Birkhoff polytope of doubly stochastic
/// matrices in `f32` with per-row max shift `m_row = max_axes(x, [-1], keepdims=true)` and
/// denominator floor `eps` (`0-ULP` GPU == CPU; `docs/FP_CONTRACT.md`).
///
/// Built strictly from `Array` / `reference::ops` primitives without an artificial subnormal
/// threshold clamp: DAZ/FTZ `reference::ops` and `reference::math::exp_f32` flush subnormal
/// intermediates identically on CPU and GPU. Any `NaN` or `+inf` logit produces canonical NaN
/// `0x7fc00000` (`+inf - +inf = NaN`); `-inf` entries alongside a finite entry evaluate to `+0.0`.
pub fn sinkhorn_knopp_with_eps(logits: &Array, iters: usize, eps: f32) -> Result<Array> {
    if !(eps > 0.0 && eps.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "mhc_sinkhorn: non-finite logits or invalid eps ({eps})"
        )));
    }
    if logits.ndim() < 2 {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected rank >= 2 [..., n, n], got {:?}",
            logits.shape()
        )));
    }
    let nd = logits.ndim();
    let (r, c) = (logits.shape()[nd - 2], logits.shape()[nd - 1]);
    if r == 0 || r != c {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected square last two dims, got [{r}, {c}]"
        )));
    }
    let dev = logits.device();
    let x = logits.try_astype(Dtype::F32)?;
    // Shift each row independently by its row max so a row sitting > ~87.34 below another row's
    // peak never collapses to FTZ zero (`docs/FP_CONTRACT.md`).
    let m_row = x.try_max_axes(&[-1], true)?;
    let shifted = x.try_binary(&m_row, BinaryOp::Sub)?;
    let mut m = shifted.try_exp()?;
    let eps_a = Array::from_slice(&[eps], &[1], dev)?;
    for _ in 0..iters {
        let rsum = m.try_sum_axes(&[-1], true)?.try_binary(&eps_a, BinaryOp::Add)?;
        m = m.try_binary(&rsum, BinaryOp::Div)?;
        let csum = m.try_sum_axes(&[-2], true)?.try_binary(&eps_a, BinaryOp::Add)?;
        m = m.try_binary(&csum, BinaryOp::Div)?;
    }
    Ok(m)
}

/// DeepSeek V4 Sinkhorn schedule for source-by-destination mixing logits.
pub fn sinkhorn_knopp_dsv4(logits: &Array, iters: usize, eps: f32) -> Result<Array> {
    validate_sinkhorn_dsv4(logits, iters, eps)?;
    let eps = Array::from_slice(&[eps], &[1], logits.device())?;
    let normalize = |matrix: &Array, axis| {
        let divisor = matrix.try_sum_axes(&[axis], true)?.try_binary(&eps, BinaryOp::Add)?;
        matrix.try_binary(&divisor, BinaryOp::Div)
    };
    let shifted = logits.try_astype(Dtype::F32)?.try_softmax(-1)?.try_binary(&eps, BinaryOp::Add)?;
    let mut matrix = normalize(&shifted, -2)?;
    for _ in 1..iters {
        matrix = normalize(&normalize(&matrix, -1)?, -2)?;
    }
    Ok(matrix)
}

pub(crate) fn validate_sinkhorn_dsv4(logits: &Array, iters: usize, eps: f32) -> Result<()> {
    if !(eps > 0.0 && eps.is_finite()) || iters == 0 {
        return Err(Error::InvalidArgument(format!(
            "mhc_sinkhorn: non-finite logits or invalid eps ({eps})"
        )));
    }
    let shape = logits.shape();
    let [.., r, c] = shape else {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected rank >= 2 [..., n, n], got {shape:?}"
        )));
    };
    if *r == 0 || r != c {
        return Err(Error::InvalidArgument(format!(
            "sinkhorn_knopp: expected square last two dims, got [{r}, {c}]"
        )));
    }

    Ok(())
}

/// mHC pre-sublayer stream aggregation: `h_pre @ x_streams` (`[B, T, 1, n] @ [B, T, n, C] -> [B, T, C]`).
pub fn mhc_pre_mix(x_streams: &Array, h_pre: &Array) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_pre_mix: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    let hp = h_pre.try_reshape(&[b, t, 1, n])?.try_astype(x_streams.dtype())?;
    hp.try_matmul(x_streams)?.try_reshape(&[b, t, c])
}

/// mHC post-sublayer doubly-stochastic residual update:
/// `x_{l+1} = H_res @ x_l + H_post * sub_out` (`[B, T, n, C]`).
pub fn mhc_post_mix(
    x_streams: &Array,
    sub_out: &Array,
    h_res: &Array,
    h_post: &Array,
) -> Result<Array> {
    let &[b, t, n, c] = x_streams.shape() else {
        return Err(Error::InvalidArgument(format!(
            "mhc_post_mix: expected x_streams [B, T, n, C], got {:?}",
            x_streams.shape()
        )));
    };
    let dt = x_streams.dtype();
    let hr = h_res.try_astype(dt)?;
    let hp = h_post.try_reshape(&[b, t, n, 1])?.try_astype(dt)?;
    let res_mix = hr.try_matmul(x_streams)?;
    let sub_exp = sub_out.try_reshape(&[b, t, 1, c])?.try_binary(&hp, BinaryOp::Mul)?;
    res_mix.try_binary(&sub_exp, BinaryOp::Add)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use reference::fp::CANONICAL_NAN_F32;
    use reference::math::exp_f32;
    use reference::ops::{add, div, sub};
    use reference::reduce::{max_row_f32, sum_row_f32};

    /// Direct `crates/reference` twin built strictly from `reference::ops::{add, sub, div}`,
    /// `reference::math::exp_f32`, and `reference::reduce::{max_row_f32, sum_row_f32}` (zero raw
    /// scalar `f32` arithmetic, zero artificial FTZ clamps).
    fn ref_sinkhorn_matrix(logits: &[f32], n: usize, iters: usize, eps: f32) -> Vec<u32> {
        let mut m = vec![0.0f32; n * n];
        for r in 0..n {
            let row = &logits[r * n..(r + 1) * n];
            let mr = max_row_f32(row);
            for c in 0..n {
                m[r * n + c] = exp_f32(sub(row[c], mr));
            }
        }
        let mut col_buf = vec![0.0f32; n];
        for _ in 0..iters {
            for r in 0..n {
                let rsum = add(sum_row_f32(&m[r * n..(r + 1) * n]), eps);
                for c in 0..n {
                    m[r * n + c] = div(m[r * n + c], rsum);
                }
            }
            for c in 0..n {
                for r in 0..n {
                    col_buf[r] = m[r * n + c];
                }
                let csum = add(sum_row_f32(&col_buf), eps);
                for r in 0..n {
                    m[r * n + c] = div(m[r * n + c], csum);
                }
            }
        }
        m.into_iter().map(f32::to_bits).collect()
    }

    #[test]
    fn sinkhorn_ftz_extreme_range_and_per_row_shift_0ulp_gpu_cpu_ref() -> Result<()> {
        // Matrix 0: extreme [-120, +120] inter-row spread (row 1 sits 230 below row 0's peak —
        // matrix-wide shift collapsed row 1 to FTZ zero; per-row shift keeps every row doubly
        // stochastic) plus intra-row FTZ subnormal band (-103.97, -87.33654).
        // Matrix 1: +/-0.0 ties and benign -inf entries.
        // Matrix 2: FTZ-suppressed column (all entries <= -95 below row peak -> 0 / (0 + eps) = +0.0).
        let n = 4usize;
        let mats: Vec<f32> = vec![
            // Matrix 0: full-support coupled rows + FTZ boundary (-87.33 normal vs -87.34/-95/-148.9 FTZ)
            120.0, 32.67, 119.5, 32.66,
            -111.5, -110.0, -114.0, -120.0,
            -87.33, -95.0, 0.0, -0.5,
            44.5, 44.0, -103.9, 45.0,
            // Matrix 1: signed zeros and benign -inf entries
            0.0, -0.0, f32::NEG_INFINITY, -1.0,
            f32::NEG_INFINITY, 2.0, -0.0, 0.0,
            -0.5, 0.25, -1.25, f32::NEG_INFINITY,
            1.0, -2.0, 0.5, -0.0,
            // Matrix 2: column 3 completely FTZ-suppressed across all rows (exercises +eps = 1e-20)
            0.0, -0.5, -1.0, -95.0,
            -1.0, 0.0, -0.25, -103.9,
            -0.25, -1.5, 0.0, -120.0,
            0.5, 0.25, 0.0, -88.0,
        ];
        let mut expected_bits = Vec::with_capacity(3 * 16);
        for ti in 0..3 {
            expected_bits.extend(ref_sinkhorn_matrix(
                &mats[ti * 16..(ti + 1) * 16],
                n,
                MHC_DEFAULT_SINKHORN_ITERS,
                MHC_DEFAULT_EPS,
            ));
        }

        let gpu = sinkhorn_knopp(
            &Array::from_slice(&mats, &[1, 3, n, n], Device::Gpu)?,
            MHC_DEFAULT_SINKHORN_ITERS,
        )?;
        let cpu = sinkhorn_knopp(
            &Array::from_slice(&mats, &[1, 3, n, n], Device::Cpu)?,
            MHC_DEFAULT_SINKHORN_ITERS,
        )?;
        let (gb, cb) = (gpu.to_bits()?, cpu.to_bits()?);
        assert_eq!(gb, cb, "sinkhorn_knopp extreme/FTZ GPU != CPU");
        assert_eq!(gb, expected_bits, "sinkhorn_knopp GPU != reference::ops twin");

        // Row 1 of matrix 0 (`[-111.5, -110, -114, -120]`) stays doubly stochastic under per-row shift.
        let gv = gpu.to_vec()?;
        let row1_sum: f32 = gv[4..8].iter().sum();
        assert!((row1_sum - 1.0).abs() < 1e-4, "row 1 collapsed under FTZ: {:?}", &gv[4..8]);
        // Benign -inf slots in matrix 1 and FTZ-suppressed column 3 in matrix 2 evaluate to +0.0.
        assert_eq!(gb[16 + 2], 0x0000_0000);
        assert_eq!(gb[16 + 4], 0x0000_0000);
        assert_eq!(gb[16 + 11], 0x0000_0000);
        for r in 0..n {
            assert_eq!(gb[32 + r * n + 3], 0x0000_0000);
        }
        Ok(())
    }

    #[test]
    fn sinkhorn_non_finite_nan_and_pos_inf_yield_canonical_nan_0ulp() -> Result<()> {
        let n = 3usize;
        // Token 0: NaN in row 0. Token 1: +inf in row 1 (`+inf - +inf = NaN`). Token 2: clean finite.
        let mats: Vec<f32> = vec![
            // Token 0: NaN
            0.5, f32::NAN, -0.5,
            0.1, 0.2, 0.3,
            -0.2, 0.4, 0.0,
            // Token 1: +inf
            0.1, 0.2, 0.3,
            -1.0, f32::INFINITY, 2.0,
            0.4, -0.1, 0.0,
            // Token 2: finite (must stay uncontaminated by tokens 0 and 1)
            0.5, -0.25, 0.75,
            -0.5, 1.0, 0.0,
            0.25, 0.125, -0.75,
        ];
        // With 0 iterations, per-row shift confines NaN/+inf strictly to the poisoned row.
        let g0 = sinkhorn_knopp(&Array::from_slice(&mats, &[1, 3, n, n], Device::Gpu)?, 0)?.to_bits()?;
        let c0 = sinkhorn_knopp(&Array::from_slice(&mats, &[1, 3, n, n], Device::Cpu)?, 0)?.to_bits()?;
        assert_eq!(g0, c0, "0-iter GPU != CPU");
        assert!(g0[0..3].iter().all(|&b| b == CANONICAL_NAN_F32));
        assert!(g0[3..9].iter().all(|&b| f32::from_bits(b).is_finite()));
        assert_eq!(g0[9 + 4], CANONICAL_NAN_F32, "+inf - +inf must be canonical NaN");
        assert!(g0[9..12].iter().all(|&b| f32::from_bits(b).is_finite()));

        // With 20 iterations, column normalization propagates canonical NaN across the poisoned
        // matrix only (0-ULP vs reference twin), leaving token 2 finite and doubly stochastic.
        let mut ref_bits = Vec::new();
        for t in 0..3 {
            ref_bits.extend(ref_sinkhorn_matrix(&mats[t * 9..(t + 1) * 9], n, 20, MHC_DEFAULT_EPS));
        }
        let g20 = sinkhorn_knopp(&Array::from_slice(&mats, &[1, 3, n, n], Device::Gpu)?, 20)?.to_bits()?;
        let c20 = sinkhorn_knopp(&Array::from_slice(&mats, &[1, 3, n, n], Device::Cpu)?, 20)?.to_bits()?;
        assert_eq!(g20, c20, "20-iter non-finite GPU != CPU");
        assert_eq!(g20, ref_bits, "20-iter non-finite GPU != reference::ops twin");
        assert!(g20[0..18].iter().all(|&b| b == CANONICAL_NAN_F32));
        assert!(g20[18..27].iter().all(|&b| f32::from_bits(b).is_finite()));
        Ok(())
    }

    #[test]
    fn sinkhorn_refuses_invalid_shapes_and_invalid_eps() -> Result<()> {
        let non_sq = Array::from_slice(&[0.0f32; 6], &[2, 3], Device::Cpu)?;
        match sinkhorn_knopp(&non_sq, 20) {
            Err(Error::InvalidArgument(msg)) => {
                assert_eq!(msg, "sinkhorn_knopp: expected square last two dims, got [2, 3]");
            }
            other => panic!("expected square-dims InvalidArgument, got {other:?}"),
        }
        let rank1 = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu)?;
        assert!(matches!(sinkhorn_knopp(&rank1, 20), Err(Error::InvalidArgument(_))));

        let sq = Array::from_slice(&[0.0f32; 4], &[2, 2], Device::Cpu)?;
        for bad_eps in [0.0f32, -1e-20, f32::NAN, f32::INFINITY] {
            match sinkhorn_knopp_with_eps(&sq, 20, bad_eps) {
                Err(Error::InvalidArgument(msg)) => {
                    assert_eq!(msg, format!("mhc_sinkhorn: non-finite logits or invalid eps ({bad_eps})"));
                }
                other => panic!("expected invalid eps error for {bad_eps}, got {other:?}"),
            }
        }
        Ok(())
    }
}
