//! Tier T1 fused decode norm dispatches (`Prim::FastNormAddNorm`, `Prim::FastAddRmsNorm`,
//! `Prim::FastMoeCombineRmsNorm`, `Prim::FastGemma4PostAttnNorms`, `Prim::FastGemma4PostFfnNorms`,
//! `msl/fast/norm_t1.metal`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, FAST_GEMMA4_NORM_MAX_ROWS, Prim};
use crate::{BinaryOp, Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

pub(crate) const MAX_MOE_TOP_K: usize = 16;
pub(crate) const MAX_GEMMA4_NORM_D: usize = 4096;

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
/// When `has_combine` is true, `inputs[2]` holds `d_exp [rows, top_k, d]` and the trailing inputs
/// hold `[w_route, idx, w_norm2]` (+ optional `down_scale`), fusing MoE combine + `post_ffw_norm_2`
/// directly into the closing FFN norm chain.
pub(crate) fn encode_gemma4_post_ffn_norms_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (eps1_bits, eps2_bits, eps3_bits, eps_y2_bits, has_scale, has_next, has_combine): (u32, u32, u32, u32, bool, bool, bool),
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
    if n > MAX_GEMMA4_NORM_D {
        return Err(Error::Internal(format!("FastGemma4PostFfnNorms requires D <= {MAX_GEMMA4_NORM_D}")));
    }
    let mut next_idx = 5usize;
    let scale_slot = if has_scale {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };
    let next_slot = if has_next {
        let idx = next_idx;
        next_idx += 1;
        Some(idx)
    } else {
        None
    };
    let (top_k, num_experts, has_down_scale, combine_slots) = if has_combine {
        let &[d_rows, tk, d_dim] = inputs[2].shape() else {
            return Err(Error::Internal("FastGemma4PostFfnNorms combine requires rank-3 d_exp".into()));
        };
        if d_rows != rows || d_dim != n || inputs.len() < next_idx + 3 {
            return Err(Error::Internal("FastGemma4PostFfnNorms combine input shape mismatch".into()));
        }
        let w_route_slot = next_idx;
        let idx_slot = next_idx + 1;
        let w_norm2_slot = next_idx + 2;
        let ds_slot = (inputs.len() > next_idx + 3).then_some(next_idx + 3);
        let n_exp = ds_slot.map_or(0u32, |s| inputs[s].size() as u32);
        (tk as u32, n_exp, ds_slot.is_some(), Some((w_route_slot, idx_slot, w_norm2_slot, ds_slot)))
    } else {
        (0u32, 0u32, false, None)
    };
    let mut p = [0u8; 48];
    p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    p[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
    p[8..12].copy_from_slice(&eps1_bits.to_ne_bytes());
    p[12..16].copy_from_slice(&eps2_bits.to_ne_bytes());
    p[16..20].copy_from_slice(&eps3_bits.to_ne_bytes());
    p[20..24].copy_from_slice(&u32::from(has_scale).to_ne_bytes());
    p[24..28].copy_from_slice(&u32::from(has_next).to_ne_bytes());
    p[28..32].copy_from_slice(&u32::from(has_combine).to_ne_bytes());
    p[32..36].copy_from_slice(&top_k.to_ne_bytes());
    p[36..40].copy_from_slice(&num_experts.to_ne_bytes());
    p[40..44].copy_from_slice(&u32::from(has_down_scale).to_ne_bytes());
    p[44..48].copy_from_slice(&eps_y2_bits.to_ne_bytes());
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
    if let Some(s) = scale_slot {
        enc.set_buffer(5, ins[s].buffer(), inputs[s].offset() * inputs[s].dtype().size());
    } else {
        enc.set_buffer(5, ins[1].buffer(), 0);
    }
    if let Some(s) = next_slot {
        enc.set_buffer(6, ins[s].buffer(), inputs[s].offset() * inputs[s].dtype().size());
    } else {
        enc.set_buffer(6, ins[3].buffer(), 0);
    }
    if let Some((wr, ix, wn2, ds)) = combine_slots {
        enc.set_buffer(7, ins[wr].buffer(), inputs[wr].offset() * inputs[wr].dtype().size());
        enc.set_buffer(8, ins[ix].buffer(), inputs[ix].offset() * inputs[ix].dtype().size());
        enc.set_buffer(9, ins[wn2].buffer(), inputs[wn2].offset() * inputs[wn2].dtype().size());
        if let Some(ds_i) = ds {
            enc.set_buffer(10, ins[ds_i].buffer(), inputs[ds_i].offset() * inputs[ds_i].dtype().size());
        } else {
            enc.set_buffer(10, ins[1].buffer(), 0);
        }
    } else {
        enc.set_buffer(7, ins[0].buffer(), 0);
        enc.set_buffer(8, ins[0].buffer(), 0);
        enc.set_buffer(9, ins[1].buffer(), 0);
        enc.set_buffer(10, ins[1].buffer(), 0);
    }
    enc.set_buffer(11, out.buffer(), 0);
    enc.set_bytes(12, &p);
    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(1024));
    Ok(1)
}

impl Array {
    /// Tier T1 fused Gemma 4 closing MoE FFN norm chain (`ExecMode::Fast`, `msl/fast/norm_t1.metal`
    /// `t1_gemma4_post_ffn_norms`): `self` is `yd1 [.., d]`; fuses
    /// `post_ffw_norm_1(yd1) + y2 -> post_ffn_norm -> + u -> opt layer_output_scale -> opt next_input_norm`
    /// for `rows <= FAST_GEMMA4_NORM_MAX_ROWS` (4096), `d <= 4096` on a 1024-thread GPU pipeline, or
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
        if dev != Device::Gpu || rows > FAST_GEMMA4_NORM_MAX_ROWS || d > MAX_GEMMA4_NORM_D || !fast_fusion_caps().1 {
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
                eps_y2_bits: 0,
                has_scale,
                has_next,
                has_combine: false,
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

    /// Tier T1 fused Gemma 4 MoE per-expert down-scale + route-weighted combine + closing FFN norm chain
    /// (`ExecMode::Fast`, `msl/fast/norm_t1.metal` `t1_gemma4_post_ffn_norms` with `has_combine = 1`):
    /// `self` is `yd1 [.., d]`; fuses `post_ffw_norm_2(combine(w_route, scale(d_exp)))` into
    /// `post_ffw_norm_1(yd1) + y2 -> post_ffn_norm -> + u -> opt layer_output_scale -> opt next_input_norm`
    /// for `rows <= FAST_GEMMA4_NORM_MAX_ROWS` (4096), `top_k <= 16`, `d <= 4096` on a 1024-thread GPU
    /// pipeline, or composes the exact unfused ops otherwise. Returns `(x, next_h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_gemma4_combine_post_ffn_norms(
        &self,
        w1: &Array,
        d_exp: &Array,
        w_route: &Array,
        idx: &Array,
        w_norm2: &Array,
        down_scale: Option<&Array>,
        w2: &Array,
        u: &Array,
        scale: Option<&Array>,
        w_next: Option<&Array>,
        eps1: f32,
        eps_y2: f32,
        eps2: f32,
        eps3: f32,
    ) -> Result<(Array, Option<Array>)> {
        if !self.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "fast_gemma4_combine_post_ffn_norms requires float input, got {:?}",
                self.dtype()
            )));
        }
        let d = self.shape().last().copied().unwrap_or(0);
        let rows = self.size().checked_div(d).unwrap_or(0);
        let (d_rows, top_k, d_dim) = if d_exp.ndim() == 3 {
            (d_exp.shape()[0], d_exp.shape()[1], d_exp.shape()[2])
        } else {
            (0, 0, 0)
        };
        let dt = self.dtype();
        let dev = self.device();
        let wt = w1.dtype();
        let ok = d > 0
            && rows > 0
            && top_k > 0
            && d_rows == rows
            && d_dim == d
            && d_exp.dtype() == dt
            && d_exp.device() == dev
            && w_route.shape() == [rows, top_k]
            && w_route.dtype() == dt
            && w_route.device() == dev
            && idx.shape() == [rows, top_k]
            && idx.dtype() == Dtype::U32
            && idx.device() == dev
            && u.shape() == self.shape()
            && u.dtype() == dt
            && u.device() == dev
            && w1.shape() == [d]
            && w_norm2.shape() == [d]
            && w2.shape() == [d]
            && w_norm2.dtype() == wt
            && w2.dtype() == wt
            && (wt == dt || wt == Dtype::F32)
            && w1.device() == dev
            && w_norm2.device() == dev
            && w2.device() == dev
            && down_scale.is_none_or(|ds| {
                ds.ndim() == 1
                    && ds.size() > 0
                    && ds.dtype() == Dtype::F32
                    && ds.device() == dev
                    && u32::try_from(ds.size()).is_ok()
            })
            && scale.is_none_or(|s| s.size() == 1 && s.dtype() == Dtype::F32 && s.device() == dev)
            && w_next.is_none_or(|wn| wn.shape() == [d] && wn.dtype() == wt && wn.device() == dev)
            && u32::try_from(self.size()).is_ok()
            && u32::try_from(d_exp.size()).is_ok();
        if !ok {
            return Err(Error::InvalidArgument(format!(
                "fast_gemma4_combine_post_ffn_norms: yd1 {:?} {:?}, d_exp {:?}, w_route {:?}, idx {:?}, u {:?}, w1 {:?} {:?}, w_norm2 {:?} {:?}, w2 {:?} {:?}",
                self.shape(),
                dt,
                d_exp.shape(),
                w_route.shape(),
                idx.shape(),
                u.shape(),
                w1.shape(),
                w1.dtype(),
                w_norm2.shape(),
                w_norm2.dtype(),
                w2.shape(),
                w2.dtype()
            )));
        }
        if dev != Device::Gpu
            || rows > FAST_GEMMA4_NORM_MAX_ROWS
            || top_k > MAX_MOE_TOP_K
            || d > MAX_GEMMA4_NORM_D
            || !fast_fusion_caps().1
        {
            let norm = |a: &Array, w: &Array, e: f32| -> Result<Array> {
                if w.dtype() == a.dtype() {
                    a.try_rms_norm(w, e)
                } else {
                    a.try_astype(w.dtype())?.try_rms_norm(w, e)?.try_astype(a.dtype())
                }
            };
            let mut d_scaled = d_exp.clone();
            if let Some(ds) = down_scale {
                let idx_flat = idx.try_reshape(&[rows * top_k])?;
                let s_exp = ds
                    .try_reshape(&[ds.size(), 1])?
                    .try_take_rows(&idx_flat)?
                    .try_reshape(&[rows, top_k, 1])?;
                d_scaled = d_scaled.try_astype(Dtype::F32)?.try_binary(&s_exp, BinaryOp::Mul)?.try_astype(dt)?;
            }
            let combined = crate::moe::combine(w_route, &d_scaled)?;
            let y2 = norm(&combined, w_norm2, eps_y2)?.try_reshape(self.shape())?;
            let y1 = norm(self, w1, eps1)?;
            let y12 = y1.try_binary(&y2, BinaryOp::Add)?;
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
            d_exp.try_contiguous()?,
            w2.try_contiguous()?,
            u.try_contiguous()?,
        ];
        if let Some(s) = scale {
            ins.push(s.try_contiguous()?);
        }
        if let Some(wn) = w_next {
            ins.push(wn.try_contiguous()?);
        }
        ins.push(w_route.try_contiguous()?);
        ins.push(idx.try_contiguous()?);
        ins.push(w_norm2.try_contiguous()?);
        if let Some(ds) = down_scale {
            ins.push(ds.try_contiguous()?);
        }
        let has_scale = scale.is_some();
        let has_next = w_next.is_some();
        let out_shape = if has_next { vec![2, rows, d] } else { vec![rows, d] };
        let packed = Array::op(
            Prim::FastGemma4PostFfnNorms {
                eps1_bits: eps1.to_bits(),
                eps2_bits: eps2.to_bits(),
                eps3_bits: eps3.to_bits(),
                eps_y2_bits: eps_y2.to_bits(),
                has_scale,
                has_next,
                has_combine: true,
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
mod tests;
