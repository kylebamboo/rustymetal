use crate::mhc::sinkhorn_knopp_dsv4;
use crate::moe::sigmoid;
use crate::nn::Linear;
use crate::{Array, BinaryOp, Dtype, MatmulImpl, Result};

use super::config::Topology;

#[derive(Clone)]
pub(crate) struct Hc {
    pub projection: Linear,
    pub base: Array,
    pub scale: Array,
}

pub(super) struct Mix {
    pub pre: Array,
    post: Array,
    comb: Array,
}

impl Hc {
    pub(super) fn mixes(&self, streams: &Array, cfg: &Topology, norm_eps: f32, mm: MatmulImpl) -> Result<Mix> {
        let [b, t, n, d] = <[usize; 4]>::try_from(streams.shape())
            .map_err(|_| crate::Error::Internal("deepseek41: invalid HC streams".into()))?;
        let flat = streams.try_reshape(&[b, t, n * d])?.try_astype(Dtype::F32)?;
        let norm = unit_norm(&flat, norm_eps, n * d)?;
        let mixes = self.projection.forward_with(&norm, mm)?.try_astype(Dtype::F32)?;
        let affine = |start, end, i| {
            mixes
                .try_slice(-1, start, end)?
                .try_binary(&self.scale.try_slice(0, i, i + 1)?, BinaryOp::Mul)?
                .try_binary(&self.base.try_slice(0, start, end)?, BinaryOp::Add)
        };
        let dev = streams.device();
        let pre =
            sigmoid(&affine(0, n, 0)?, Dtype::F32)?.try_binary(&Array::scalar(cfg.hc_eps, dev)?, BinaryOp::Add)?;
        let post = sigmoid(&affine(n, 2 * n, 1)?, Dtype::F32)?.try_binary(&Array::scalar(2.0, dev)?, BinaryOp::Mul)?;
        let comb = affine(2 * n, (2 + n) * n, 2)?.try_reshape(&[b, t, n, n])?;
        Ok(Mix { pre, post, comb })
    }
}

impl Mix {
    pub(super) fn apply(&self, residual: &Array, output: &Array, cfg: &Topology, mm: MatmulImpl) -> Result<Array> {
        if mm == MatmulImpl::Fast {
            return crate::mhc::fast::mhc_dsv4_t1(residual, output, &self.comb, &self.post, cfg.hc_iters, cfg.hc_eps);
        }
        let comb = sinkhorn_knopp_dsv4(&self.comb, cfg.hc_iters, cfg.hc_eps)?;
        apply_exact(residual, output, &self.post, &comb)
    }
}

fn apply_exact(residual: &Array, output: &Array, post: &Array, comb: &Array) -> Result<Array> {
    let shape = residual.shape();
    let (b, t, hc, d) = (shape[0], shape[1], shape[2], shape[3]);
    let streams = residual.try_astype(Dtype::F32)?;
    let x = output.try_astype(Dtype::F32)?.try_reshape(&[b, t, 1, d])?;
    let mut result = x.try_binary(&post.try_reshape(&[b, t, hc, 1])?, BinaryOp::Mul)?;
    for src in 0..hc {
        let row = comb.try_slice(2, src, src + 1)?.try_reshape(&[b, t, hc, 1])?;
        let term = streams.try_slice(2, src, src + 1)?.try_binary(&row, BinaryOp::Mul)?;
        result = result.try_binary(&term, BinaryOp::Add)?;
    }
    result.try_astype(residual.dtype())
}

pub(super) fn collapse(streams: &Array, pre: &Array, mm: MatmulImpl) -> Result<Array> {
    if mm == MatmulImpl::Fast {
        return crate::mhc::fast::mhc_pre_mix_mode(streams, pre, true);
    }
    let shape = streams.shape();
    let (b, t, hc, d) = (shape[0], shape[1], shape[2], shape[3]);
    let x = streams.try_astype(Dtype::F32)?;
    let pre = pre.try_reshape(&[b, t, hc, 1])?;
    let term = |src| {
        x.try_slice(2, src, src + 1)?
            .try_binary(&pre.try_slice(2, src, src + 1)?, BinaryOp::Mul)
    };
    let mut result = term(0)?;
    for src in 1..hc {
        result = result.try_binary(&term(src)?, BinaryOp::Add)?;
    }
    result.try_reshape(&[b, t, d])?.try_astype(streams.dtype())
}

pub(super) fn unit_norm(x: &Array, eps: f32, d: usize) -> Result<Array> {
    let gamma = Array::scalar(1.0, x.device())?
        .try_broadcast_to(&[d])?
        .try_contiguous()?;
    x.try_rms_norm(&gamma, eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use reference::norm::softmax_row;
    use reference::ops::{add, div};
    use reference::reduce::sum_row_f32;

    #[test]
    fn deepseek41_sinkhorn_column_first_and_transposed_residual() -> Result<()> {
        let logits = [8.0, -2.0, -5.0, 0.0, 1.0, 0.5, -0.5, 2.0, -1.0];
        let eps = 0.03125;
        let mut reference: Vec<f32> = logits
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|row| softmax_row(row))
            .map(|p| add(p, eps))
            .collect();
        for axis in [0, 1, 0, 1, 0] {
            for i in 0..3 {
                let slots = if axis == 0 {
                    [i, i + 3, i + 6]
                } else {
                    [i * 3, i * 3 + 1, i * 3 + 2]
                };
                let denom = add(sum_row_f32(&slots.map(|j| reference[j])), eps);
                for j in slots {
                    reference[j] = div(reference[j], denom);
                }
            }
        }
        let expected: Vec<u32> = reference.into_iter().map(f32::to_bits).collect();
        for dev in [Device::Cpu, Device::Gpu] {
            let a = Array::from_slice(&logits, &[1, 1, 3, 3], dev)?;
            assert_eq!(sinkhorn_knopp_dsv4(&a, 3, eps)?.to_bits()?, expected);

            let streams = Array::from_slice(&[3.0, 7.0], &[1, 1, 2, 1], dev)?;
            let weights = Array::from_slice(&[1.0, 2.0, 4.0, 8.0], &[1, 1, 2, 2], dev)?;
            let zeros = Array::from_slice(&[0.0, 0.0], &[1, 1, 2], dev)?;
            let out = apply_exact(&streams, &Array::from_slice(&[0.0], &[1, 1, 1], dev)?, &zeros, &weights)?;
            assert_eq!(out.to_bits()?, [31.0f32.to_bits(), 62.0f32.to_bits()]);
        }
        Ok(())
    }
    #[test]
    fn deepseek41_hc_post_starts_with_the_post_term_before_adding_each_source() -> Result<()> {
        for dev in [Device::Cpu, Device::Gpu] {
            let streams = Array::from_slice(&[16777216.0, -16777216.0], &[1, 1, 2, 1], dev)?;
            let post = Array::from_slice(&[1.0, 1.0], &[1, 1, 2], dev)?;
            let comb = Array::from_slice(&[1.0, 1.0, 1.0, 1.0], &[1, 1, 2, 2], dev)?;
            let output = Array::from_slice(&[1.0], &[1, 1, 1], dev)?;
            let result = apply_exact(&streams, &output, &post, &comb)?;
            let expected = add(add(1.0, 16777216.0), -16777216.0).to_bits();
            assert_eq!(result.to_bits()?, [expected; 2]);
            assert_ne!(expected, add(1.0, add(16777216.0, -16777216.0)).to_bits());
        }
        Ok(())
    }
    #[test]
    fn deepseek41_mhc_dsv4_fast_matches_exact_transpose_ftz_and_token_isolation() -> Result<()> {
        use crate::mhc::fast::mhc_dsv4_t1;
        use reference::check::max_abs_diff;
        let dev = Device::Cpu;
        let streams = Array::from_slice(&[0.0; 17], &[1, 1, 17, 1], dev)?;
        let logits = Array::from_slice(&[0.0; 17 * 17], &[1, 1, 17, 17], dev)?;
        assert!(matches!(mhc_dsv4_t1(&streams, &streams, &logits, &streams, 20, 1e-20),
            Err(crate::Error::Unsupported(m)) if m == "FastMhcSinkhornPost requires at most 16 streams"));
        let finite = [120.0, 119.5, 32.66, -120.0, -110.0, -111.5, -87.34, 0.0, f32::NEG_INFINITY];
        let mut nan = finite;
        nan[2] = f32::NAN;
        let mut pos_inf = finite;
        pos_inf[6] = f32::INFINITY;
        for (dt, tol) in [(Dtype::F32, 1e-4), (Dtype::F16, 2e-2), (Dtype::BF16, 3e-2)] {
            for device in [Device::Cpu, Device::Gpu] {
                let logits = Array::from_slice(&[nan, finite, pos_inf].concat(), &[1, 3, 3, 3], device)?;
                let streams = Array::from_slice(&[0.25, -0.5, 1.5, 0.5, 4.0, -2.0].repeat(3), &[1, 3, 3, 2], device)?.try_astype(dt)?;
                let output = Array::from_slice(&[0.5, -1.0].repeat(3), &[1, 3, 2], device)?.try_astype(dt)?;
                let post = Array::from_slice(&[0.03125, 0.25, 1.0].repeat(3), &[1, 3, 3], device)?;
                for iters in [1, 20] {
                    for eps in [1e-20, 0.03125] {
                        let comb = sinkhorn_knopp_dsv4(&logits, iters, eps)?;
                        let want = apply_exact(&streams, &output, &post, &comb)?.to_vec()?;
                        let fast = || mhc_dsv4_t1(&streams, &output, &logits, &post, iters, eps);
                        let got = fast()?.to_vec()?;
                        let err = max_abs_diff(&got[6..12], &want[6..12]);
                        assert!(err <= tol, "{device:?} {dt:?} {iters} {eps}: {err} > {tol}");
                        assert!(got[..6].iter().chain(&got[12..]).all(|x| x.to_bits() == 0x7fc00000));
                        assert_eq!(fast()?.to_bits()?, fast()?.to_bits()?);
                    }
                }
                assert!(matches!(mhc_dsv4_t1(&streams, &output, &logits, &post, 20, 0.0),
                    Err(crate::Error::InvalidArgument(m)) if m == "mhc_sinkhorn: non-finite logits or invalid eps (0)"));
                let nonsquare = logits.try_slice(-1, 0, 2)?;
                assert!(matches!(mhc_dsv4_t1(&streams, &output, &nonsquare, &post, 20, 1e-20),
                    Err(crate::Error::InvalidArgument(m)) if m == "sinkhorn_knopp: expected square last two dims, got [3, 2]"));
            }
        }
        Ok(())
    }
}
