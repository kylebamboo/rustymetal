//! Tier T1 fused decode norm dispatches (`Prim::FastNormAddNorm`, `Prim::FastAddRmsNorm`,
//! `Prim::FastMoeCombineRmsNorm`, `Prim::FastGemma4PostAttnNorms`, `Prim::FastGemma4PostFfnNorms`,
//! `msl/fast/norm_t1.metal`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, FAST_NORM_PAIR_MAX_ROWS, Prim};
use crate::{BinaryOp, Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

static FORCE_NO_FUSION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test hook (`rustymetal::force_no_fast_fusion`): behave as a device without the capabilities the fused Fast decode
/// ops need, so their builders compose the unfused ops.
pub(crate) fn force_no_fast_fusion(off: bool) {
    FORCE_NO_FUSION.store(off, std::sync::atomic::Ordering::Relaxed);
}

/// Whether Fast-tier decode fusions are enabled (`!force_no_fast_fusion`).
#[inline]
pub(crate) fn fast_fusion_enabled() -> bool {
    !FORCE_NO_FUSION.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether this device runs the fused decode ops (`.0`: `simd_sum`-only decode fusions such as
/// `FastFlashDecodeGated`, `FastGatherGgufSwiGluOai`, and `FastGatherGgufMatmulBias`, enabled
/// whenever a Metal context is available and `!FORCE_NO_FUSION`; `.1`: `FastNormAddNorm` /
/// `FastAddRmsNorm` / `FastMoeCombineRmsNorm` / `FastGemma4PostAttnNorms`, requiring 1024-thread
/// pipelines). Decided when an op is built, so no op is ever created that the encoder would refuse.
pub(crate) fn fast_fusion_caps() -> (bool, bool) {
    static NORM_TG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if FORCE_NO_FUSION.load(std::sync::atomic::Ordering::Relaxed) {
        return (false, false);
    }
    let Ok(ctx) = crate::context() else { return (false, false) };
    let norm = *NORM_TG.get_or_init(|| {
        [
            "t1_attn_norm_add_norm_f32_f32",
            "t1_attn_add_rms_norm_f32_f32",
            "t1_moe_combine_rms_norm_f32_f32",
            "t1_gemma4_post_attn_norms_f32_f32",
            "t1_gemma4_post_ffn_norms_f32_f32",
        ]
        .iter()
        .all(|k| ctx.pipeline(k).is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 1024))
    });
    (true, norm)
}

pub(crate) fn check_norm_pair_tg(max_threads: usize) -> Result<()> {
    if max_threads < 1024 {
        return Err(Error::Internal(
            "fused norm pair on a pipeline under 1024 threads (refused at op construction)".into(),
        ));
    }
    Ok(())
}

pub(crate) fn check_gemma4_norm_tg(max_threads: usize) -> Result<()> {
    if max_threads < 1024 {
        return Err(Error::Internal(
            "fused Gemma4 norm kernel on a pipeline under 1024 threads (refused at op construction)".into(),
        ));
    }
    Ok(())
}

/// Encode `Prim::FastNormAddNorm` on GPU via `t1_attn_norm_add_norm_{f32,f16,bf16}`: one 1024-thread
/// threadgroup per row, output `[2, rows, n]`.
pub(crate) fn encode_norm_add_norm_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (eps1_bits, eps2_bits): (u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let n = inputs[1].size();
    let rows = inputs[0].size().checked_div(n).unwrap_or(0);
    if rows == 0 {
        return Ok(0);
    }
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps1_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&eps2_bits.to_ne_bytes());
    let pso = ctx.pipeline(&format!("t1_attn_norm_add_norm_{}_{}", node.dtype().name(), inputs[1].dtype().name()))?;
    check_norm_pair_tg(pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(4) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(4, out.buffer(), 0);
    enc.set_bytes(5, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

/// Encode `Prim::FastAddRmsNorm` on GPU via `t1_attn_add_rms_norm_<dt>_<wt>`: one 1024-thread
/// threadgroup per row, packed output `[2, rows, n]` (`[s = R(x + out), h = R(rms_norm(s, w))]`).
pub(crate) fn encode_add_rms_norm_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    eps_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let n = inputs[2].size();
    let rows = inputs[0].size().checked_div(n).unwrap_or(0);
    if rows == 0 || n == 0 {
        return Ok(0);
    }
    let mut p = [0u8; 16];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&0u32.to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_attn_add_rms_norm_{}_{}",
        node.dtype().name(),
        inputs[2].dtype().name()
    ))?;
    check_norm_pair_tg(pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(3) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(3, out.buffer(), 0);
    enc.set_bytes(4, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

/// Encode `Prim::FastMoeCombineRmsNorm` on GPU via `t1_moe_combine_rms_norm_<dt>_<wt>`: one
/// 1024-thread threadgroup per row, output `[rows, d]`.
pub(crate) fn encode_moe_combine_rms_norm_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    eps_bits: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let &[rows, top_k, d] = inputs[0].shape() else {
        return Err(Error::Internal("FastMoeCombineRmsNorm requires rank-3 d_exp".into()));
    };
    if rows == 0 || d == 0 {
        return Ok(0);
    }
    let has_scale = inputs.len() >= 5;
    let num_experts = if has_scale { inputs[4].size() as u32 } else { 0 };
    let mut p = [0u8; 24];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&(d as u32).to_ne_bytes());
    p[12..16].copy_from_slice(&num_experts.to_ne_bytes());
    p[16..20].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
    p[20..24].copy_from_slice(&eps_bits.to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_moe_combine_rms_norm_{}_{}",
        node.dtype().name(),
        inputs[3].dtype().name()
    ))?;
    check_gemma4_norm_tg(pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(4) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    if has_scale {
        enc.set_buffer(4, ins[4].buffer(), inputs[4].offset() * inputs[4].dtype().size());
    } else {
        enc.set_buffer(4, ins[3].buffer(), 0);
    }
    enc.set_buffer(5, out.buffer(), 0);
    enc.set_bytes(6, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

/// Encode `Prim::FastGemma4PostAttnNorms` on GPU via `t1_gemma4_post_attn_norms_<dt>_<wt>`: one
/// 1024-thread threadgroup per row, packed output `[r_in (F32) | u | h_mlp | h2]`.
pub(crate) fn encode_gemma4_post_attn_norms_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (eps1_bits, eps2_bits): (u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let n = inputs[1].size();
    let rows = inputs[0].size().checked_div(n).unwrap_or(0);
    if rows == 0 || n == 0 {
        return Ok(0);
    }
    let inv_sqrt_n = reference::ops::div(1.0, reference::ops::sqrt(n as f32));
    let mut p = [0u8; 20];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps1_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&eps2_bits.to_ne_bytes());
    p[16..20].copy_from_slice(&inv_sqrt_n.to_bits().to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_gemma4_post_attn_norms_{}_{}",
        node.dtype().name(),
        inputs[1].dtype().name()
    ))?;
    check_gemma4_norm_tg(pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(6) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(6, out.buffer(), 0);
    enc.set_bytes(7, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

/// Encode `Prim::FastGemma4PostFfnNorms` on GPU via `t1_gemma4_post_ffn_norms_<dt>_<wt>`: one
/// 1024-thread threadgroup per row, output `[rows, d]` (`!has_next`) or `[2, rows, d]` (`has_next`).
pub(crate) fn encode_gemma4_post_ffn_norms_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (eps1_bits, eps2_bits, eps3_bits, has_scale, has_next): (u32, u32, u32, bool, bool),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    let n = inputs[1].size();
    let rows = inputs[0].size().checked_div(n).unwrap_or(0);
    if rows == 0 || n == 0 {
        return Ok(0);
    }
    if n > 4096 {
        return Err(Error::Internal("FastGemma4PostFfnNorms requires D <= 4096".into()));
    }
    let mut p = [0u8; 32];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps1_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&eps2_bits.to_ne_bytes());
    p[16..20].copy_from_slice(&eps3_bits.to_ne_bytes());
    p[20..24].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
    p[24..28].copy_from_slice(&u32::from(has_next).to_ne_bytes());
    let pso = ctx.pipeline(&format!(
        "t1_gemma4_post_ffn_norms_{}_{}",
        node.dtype().name(),
        inputs[1].dtype().name()
    ))?;
    check_gemma4_norm_tg(pso.max_total_threads_per_threadgroup())?;
    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(5) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    let mut next_idx = 5usize;
    if has_scale {
        enc.set_buffer(5, ins[next_idx].buffer(), inputs[next_idx].offset() * inputs[next_idx].dtype().size());
        next_idx += 1;
    } else {
        enc.set_buffer(5, ins[1].buffer(), 0);
    }
    if has_next {
        enc.set_buffer(6, ins[next_idx].buffer(), inputs[next_idx].offset() * inputs[next_idx].dtype().size());
    } else {
        enc.set_buffer(6, ins[3].buffer(), 0);
    }
    enc.set_buffer(7, out.buffer(), 0);
    enc.set_bytes(8, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

impl Array {
    /// Tier T1 fused Gemma 4 closing MoE FFN norm chain (`ExecMode::Fast`, `msl/fast/norm_t1.metal`
    /// `t1_gemma4_post_ffn_norms`): `self` is `yd1 [.., d]`; fuses
    /// `post_ffw_norm_1(yd1) + y2 -> post_ffn_norm -> + u -> opt layer_output_scale -> opt next_input_norm`
    /// for `rows <= FAST_NORM_PAIR_MAX_ROWS` (16), `d <= 4096` on a 1024-thread GPU pipeline, or
    /// composes the exact unfused ops otherwise. Returns `(x, next_h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_gemma4_post_ffn_norms(
        &self,
        w1: &Array,
        y2: &Array,
        w2: &Array,
        u: &Array,
        scale: Option<&Array>,
        w_next: Option<&Array>,
        eps1: f32,
        eps2: f32,
        eps3: f32,
    ) -> Result<(Array, Option<Array>)> {
        if !self.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "fast_gemma4_post_ffn_norms requires float input, got {:?}",
                self.dtype()
            )));
        }
        let d = self.shape().last().copied().unwrap_or(0);
        let rows = self.size().checked_div(d).unwrap_or(0);
        let dt = self.dtype();
        let dev = self.device();
        let wt = w1.dtype();
        let ok = d > 0
            && rows > 0
            && y2.shape() == self.shape()
            && y2.dtype() == dt
            && y2.device() == dev
            && u.shape() == self.shape()
            && u.dtype() == dt
            && u.device() == dev
            && w1.shape() == [d]
            && w2.shape() == [d]
            && w2.dtype() == wt
            && (wt == dt || wt == Dtype::F32)
            && w1.device() == dev
            && w2.device() == dev
            && scale.is_none_or(|s| s.size() == 1 && s.dtype() == Dtype::F32 && s.device() == dev)
            && w_next.is_none_or(|wn| wn.shape() == [d] && wn.dtype() == wt && wn.device() == dev)
            && u32::try_from(self.size()).is_ok();
        if !ok {
            return Err(Error::InvalidArgument(format!(
                "fast_gemma4_post_ffn_norms: yd1 {:?} {:?}, y2 {:?}, u {:?}, w1 {:?} {:?}, w2 {:?} {:?}",
                self.shape(),
                dt,
                y2.shape(),
                u.shape(),
                w1.shape(),
                w1.dtype(),
                w2.shape(),
                w2.dtype()
            )));
        }
        if dev != Device::Gpu || rows > FAST_NORM_PAIR_MAX_ROWS || d > 4096 || !fast_fusion_caps().1 {
            let norm = |a: &Array, w: &Array, e: f32| -> Result<Array> {
                if w.dtype() == a.dtype() {
                    a.try_rms_norm(w, e)
                } else {
                    a.try_astype(w.dtype())?.try_rms_norm(w, e)?.try_astype(a.dtype())
                }
            };
            let y1 = norm(self, w1, eps1)?;
            let y12 = y1.try_binary(y2, BinaryOp::Add)?;
            let y_ffn = norm(&y12, w2, eps2)?;
            let mut z = u.try_binary(&y_ffn, BinaryOp::Add)?;
            if let Some(s) = scale {
                z = z.try_astype(Dtype::F32)?.try_binary(s, BinaryOp::Mul)?.try_astype(dt)?;
            }
            let h_next = match w_next {
                Some(wn) => Some(norm(&z, wn, eps3)?),
                None => None,
            };
            return Ok((z, h_next));
        }
        let mut ins = vec![
            self.try_contiguous()?,
            w1.try_contiguous()?,
            y2.try_contiguous()?,
            w2.try_contiguous()?,
            u.try_contiguous()?,
        ];
        if let Some(s) = scale {
            ins.push(s.try_contiguous()?);
        }
        if let Some(wn) = w_next {
            ins.push(wn.try_contiguous()?);
        }
        let has_scale = scale.is_some();
        let has_next = w_next.is_some();
        let out_shape = if has_next { vec![2, rows, d] } else { vec![rows, d] };
        let packed = Array::op(
            Prim::FastGemma4PostFfnNorms {
                eps1_bits: eps1.to_bits(),
                eps2_bits: eps2.to_bits(),
                eps3_bits: eps3.to_bits(),
                has_scale,
                has_next,
            },
            dt,
            out_shape,
            dev,
            ins,
        )?;
        if has_next {
            let x_out = packed.try_slice(0, 0, 1)?.try_reshape(self.shape())?;
            let h_next = packed.try_slice(0, 1, 2)?.try_reshape(self.shape())?;
            Ok((x_out, Some(h_next)))
        } else {
            Ok((packed.try_reshape(self.shape())?, None))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{check_gemma4_norm_tg, check_norm_pair_tg};
    use crate::array::Prim;
    use crate::{Array, Device, Dtype, Error};

    #[test]
    fn fast_gemma4_norm_prims_refuse_cpu_with_verbatim_strings() {
        let d_exp = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
        let w_route = Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Cpu).unwrap();
        let idx = Array::from_indices(&[0u32, 1], &[1, 2], Device::Cpu).unwrap();
        let w_norm = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
        let comb = Array::op(
            Prim::FastMoeCombineRmsNorm { eps_bits: 1e-6f32.to_bits() },
            Dtype::F32,
            vec![1, 4],
            Device::Cpu,
            vec![d_exp, w_route, idx, w_norm.clone()],
        )
        .unwrap();
        match comb.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastMoeCombineRmsNorm is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim Unsupported error, got {other:?}"),
        }

        let yo = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let x = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let post = Array::op(
            Prim::FastGemma4PostAttnNorms {
                eps1_bits: 1e-6f32.to_bits(),
                eps2_bits: 1e-6f32.to_bits(),
            },
            Dtype::F32,
            vec![4, 1, 4],
            Device::Cpu,
            vec![yo, w_norm.clone(), x, w_norm.clone(), w_norm.clone(), w_norm],
        )
        .unwrap();
        match post.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastGemma4PostAttnNorms is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim Unsupported error, got {other:?}"),
        }

        let x_cpu = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let o_cpu = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let w_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
        let add_norm = Array::op(
            Prim::FastAddRmsNorm { eps_bits: 1e-5f32.to_bits() },
            Dtype::F32,
            vec![2, 1, 4],
            Device::Cpu,
            vec![x_cpu, o_cpu, w_cpu],
        )
        .unwrap();
        match add_norm.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastAddRmsNorm is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim Unsupported error, got {other:?}"),
        }

        let yd_cpu = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let y2_cpu = Array::from_slice(&[0.5f32; 4], &[1, 4], Device::Cpu).unwrap();
        let u_cpu = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Cpu).unwrap();
        let wn_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
        let post_ffn = Array::op(
            Prim::FastGemma4PostFfnNorms {
                eps1_bits: 1e-6f32.to_bits(),
                eps2_bits: 1e-6f32.to_bits(),
                eps3_bits: 1e-6f32.to_bits(),
                has_scale: false,
                has_next: false,
            },
            Dtype::F32,
            vec![1, 4],
            Device::Cpu,
            vec![yd_cpu, wn_cpu.clone(), y2_cpu, wn_cpu, u_cpu],
        )
        .unwrap();
        match post_ffn.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastGemma4PostFfnNorms is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim Unsupported error, got {other:?}"),
        }
    }

    #[test]
    fn fast_add_rms_norm_pipeline_under_1024_threads_returns_verbatim_internal_error() {
        assert!(check_norm_pair_tg(1024).is_ok());
        for bad in [0usize, 128, 256, 512, 1023] {
            match check_norm_pair_tg(bad) {
                Err(Error::Internal(msg)) => {
                    assert_eq!(
                        msg,
                        "fused norm pair on a pipeline under 1024 threads (refused at op construction)"
                    );
                }
                other => panic!("expected verbatim Internal error for {bad}, got {other:?}"),
            }
        }
    }

    #[test]
    fn fast_gemma4_norm_pipeline_under_1024_threads_returns_verbatim_internal_error() {
        assert!(check_gemma4_norm_tg(1024).is_ok());
        for bad in [0usize, 128, 256, 512, 1023] {
            match check_gemma4_norm_tg(bad) {
                Err(Error::Internal(msg)) => {
                    assert_eq!(
                        msg,
                        "fused Gemma4 norm kernel on a pipeline under 1024 threads (refused at op construction)"
                    );
                }
                other => panic!("expected verbatim Internal error for {bad}, got {other:?}"),
            }
        }
    }

    #[test]
    fn fast_gemma4_norm_prims_and_fast_bytes_view_refuse_autodiff() {
        let d_exp = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let w_route = Array::from_slice(&[0.5f32, 0.5], &[1, 2], Device::Gpu).unwrap();
        let idx = Array::from_indices(&[0u32, 1], &[1, 2], Device::Gpu).unwrap();
        let w_norm = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();
        let err = crate::grad::value_and_grad(
            |p| {
                p[0].try_fast_moe_combine_rms_norm(&w_route, &idx, &w_norm, None, 1e-6)?
                    .try_sum_axes(&[0, 1], false)
            },
            std::slice::from_ref(&d_exp),
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected grad error: {err:?}"
        );

        let yo = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Gpu).unwrap();
        let x = Array::from_slice(&[2.0f32; 4], &[1, 4], Device::Gpu).unwrap();
        for pick_rin in [false, true] {
            let err = crate::grad::value_and_grad(
                |p| {
                    let (u, _, _, r_in) = p[0].try_fast_gemma4_post_attn_norms(
                        &w_norm, &x, &w_norm, &w_norm, &w_norm, 1e-6, 1e-6,
                    )?;
                    let t = if pick_rin { r_in } else { u };
                    t.try_sum_axes(&[0, 1], false)
                },
                std::slice::from_ref(&yo),
            )
            .unwrap_err();
            assert!(
                matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
                "pick_rin={pick_rin}: unexpected grad error: {err:?}"
            );
        }

        for pick_h in [false, true] {
            let err = crate::grad::value_and_grad(
                |p| {
                    let (s, h) = p[0].try_fast_add_rms_norm(&yo, &w_norm, 1e-5)?;
                    let t = if pick_h { h } else { s };
                    t.try_sum_axes(&[0, 1], false)
                },
                std::slice::from_ref(&x),
            )
            .unwrap_err();
            assert!(
                matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
                "pick_h={pick_h}: unexpected grad error: {err:?}"
            );
        }

        let sc = Array::from_slice(&[0.9f32], &[1], Device::Gpu).unwrap();
        for pick_next in [false, true] {
            let err = crate::grad::value_and_grad(
                |p| {
                    let (z, h_nxt) = p[0].try_fast_gemma4_post_ffn_norms(
                        &w_norm,
                        &x,
                        &w_norm,
                        &x,
                        Some(&sc),
                        Some(&w_norm),
                        1e-6,
                        1e-6,
                        1e-6,
                    )?;
                    let t = if pick_next { h_nxt.unwrap() } else { z };
                    t.try_sum_axes(&[0, 1], false)
                },
                std::slice::from_ref(&yo),
            )
            .unwrap_err();
            assert!(
                matches!(&err, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
                "pick_next={pick_next}: unexpected grad error: {err:?}"
            );
        }
    }

    #[test]
    fn fast_fusion_caps_enables_simd_sum_decode_fusions_when_context_present() {
        assert!(super::fast_fusion_enabled());
        let (decode_cap, norm_cap) = super::fast_fusion_caps();
        assert_eq!(decode_cap, crate::context().is_ok());
        if let Ok(ctx) = crate::context() {
            let want_norm = [
                "t1_attn_norm_add_norm_f32_f32",
                "t1_attn_add_rms_norm_f32_f32",
                "t1_moe_combine_rms_norm_f32_f32",
                "t1_gemma4_post_attn_norms_f32_f32",
                "t1_gemma4_post_ffn_norms_f32_f32",
            ]
            .iter()
            .all(|k| ctx.pipeline(k).is_ok_and(|p| p.max_total_threads_per_threadgroup() >= 1024));
            assert_eq!(norm_cap, want_norm);
        }
    }
}
