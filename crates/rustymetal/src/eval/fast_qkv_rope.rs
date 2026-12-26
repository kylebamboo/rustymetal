//! Tier T1 zero-SRAM, zero-barrier fused per-head QK-RMSNorm (+ optional unit V-RMSNorm) + RoPE
//! + `[B, T, H, D] -> [B, H, T, D]` layout transpose (`Prim::FastQkvRmsNormRope`,
//!   `t1_qkv_rms_norm_rope_<dt>_<wt>`, `msl/fast/qkv_norm_rope_t1.metal`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Device, Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

const FLAG_TRADITIONAL: u8 = 1 << 0;
const FLAG_EMIT_V: u8 = 1 << 1;
const FLAG_V_UNIT_NORM: u8 = 1 << 2;
const FLAG_EMIT_K: u8 = 1 << 3;
const MAX_HEAD_DIM: usize = 512;

/// Minimum sequence length `T` for model call-site dispatch of `Prim::FastQkvRmsNormRope`
/// (`nn/model.rs` and `gemma4.rs`).
///
/// Measured on M3 Ultra (`fd21290e` vs `98716927`, `Qwen3-8B-Q6_K` and `gemma-4-26B-A4B-it-Q4_0`):
/// at `B = 1, T = 1`, `Prim::FastQkvRmsNormRope` is `Role::Opaque` and writes `F32`, which
/// de-fuses KV `Cast(F32 -> BF16/F16)` into an extra serial GPU barrier per layer, adds a
/// redundant raw `V` copy when `!v_unit_norm`, and under-saturates 80 cores (`tg64` −2.02% /
/// −3.58%). At `T >= 2`, stacked QKV slices and `[B, T, H, D] -> [B, H, T, D]` transposes are
/// non-contiguous, so `FastQkvRmsNormRope` eliminates 2–5 full-tensor copies and saturates the
/// GPU (`pp512` +1.16% / +3.65%). Direct `Array::try_fast_qkv_rms_norm_rope` still accepts
/// `T >= 1` for unit and FP verification tests.
pub(crate) const T1_QKV_NORM_ROPE_MIN_T: usize = 2;

fn ensure_last_contiguous(a: &Array) -> Result<Array> {
    let st = a.strides();
    if st.len() == 3 && st[2] == 1 && st[0] >= 0 && st[1] >= 0 {
        Ok(a.clone())
    } else {
        a.try_contiguous()
    }
}

fn rms_norm_with_w(x: &Array, w: &Array, eps: f32) -> Result<Array> {
    if w.dtype() == Dtype::F32 && x.dtype() != Dtype::F32 {
        x.try_astype(Dtype::F32)?.try_rms_norm(w, eps)?.try_astype(x.dtype())
    } else {
        x.try_rms_norm(w, eps)
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_qkv_inputs(
    yq: &Array,
    yk: Option<&Array>,
    yv: Option<&Array>,
    q_norm_w: &Array,
    k_norm_w: Option<&Array>,
    cos: &Array,
    sin: &Array,
    d: usize,
    (q_eps, k_eps, v_eps): (f32, f32, f32),
) -> Option<(usize, usize, usize, usize, usize, usize)> {
    let &[b, t, q_dim] = yq.shape() else { return None };
    let dt = yq.dtype();
    let wt = q_norm_w.dtype();
    let dev = yq.device();
    if b == 0
        || t == 0
        || !(2..=MAX_HEAD_DIM).contains(&d)
        || !d.is_multiple_of(2)
        || q_dim == 0
        || !q_dim.is_multiple_of(d)
        || !dt.is_float()
        || !wt.is_float()
        || q_norm_w.shape() != [d]
        || q_norm_w.device() != dev
        || !q_eps.is_finite()
        || !k_eps.is_finite()
        || !v_eps.is_finite()
    {
        return None;
    }
    let hq = q_dim / d;
    let hk = match (yk, k_norm_w) {
        (Some(k), Some(kw)) => {
            let &[kb, kt, k_dim] = k.shape() else { return None };
            if kb != b
                || kt != t
                || k_dim == 0
                || !k_dim.is_multiple_of(d)
                || k.dtype() != dt
                || k.device() != dev
                || kw.shape() != [d]
                || kw.dtype() != wt
                || kw.device() != dev
            {
                return None;
            }
            k_dim / d
        }
        (None, None) => 0,
        _ => return None,
    };
    let hv = match yv {
        Some(v) => {
            let &[vb, vt, v_dim] = v.shape() else { return None };
            if vb != b
                || vt != t
                || v_dim == 0
                || !v_dim.is_multiple_of(d)
                || v.dtype() != dt
                || v.device() != dev
            {
                return None;
            }
            v_dim / d
        }
        None => 0,
    };
    if cos.ndim() != 2
        || sin.ndim() != 2
        || cos.shape() != sin.shape()
        || cos.shape()[0] != t
        || cos.dtype() != Dtype::F32
        || sin.dtype() != Dtype::F32
        || cos.device() != dev
        || sin.device() != dev
    {
        return None;
    }
    let half_r = cos.shape()[1];
    if half_r.checked_mul(2).is_none_or(|rd| rd > d) {
        return None;
    }
    let total_heads = hq.checked_add(hk)?.checked_add(hv)?;
    let _out_elems = b
        .checked_mul(total_heads)?
        .checked_mul(t)?
        .checked_mul(d)?;
    if u32::try_from(b).is_err()
        || u32::try_from(t).is_err()
        || u32::try_from(total_heads).is_err()
        || u16::try_from(d).is_err()
        || u16::try_from(half_r).is_err()
    {
        return None;
    }
    Some((b, t, hq, hk, hv, half_r))
}

impl Array {
    /// Tier T1 zero-SRAM fused per-head QK-RMSNorm (+ optional unit V-RMSNorm) + RoPE +
    /// `[B, T, H, D] -> [B, H, T, D]` layout transpose (`ExecMode::Fast`, GPU-only).
    ///
    /// `self` is `yq [B, T, H_q * D]`. Returns zero-copy `try_slice(1, ...)` views `(q, k, v)`
    /// over packed `[B, H_q + H_k + H_v, T, D]`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_qkv_rms_norm_rope(
        &self,
        yk: Option<&Array>,
        yv: Option<&Array>,
        q_norm_w: &Array,
        k_norm_w: Option<&Array>,
        cos: &Array,
        sin: &Array,
        d: usize,
        eps: (f32, f32, f32),
        traditional: bool,
        v_unit_norm: bool,
    ) -> Result<(Array, Option<Array>, Option<Array>)> {
        let Some((b, t, hq, hk, hv, half_r)) =
            validate_qkv_inputs(self, yk, yv, q_norm_w, k_norm_w, cos, sin, d, eps)
        else {
            return Err(Error::InvalidArgument(format!(
                "fast_qkv_rms_norm_rope: invalid inputs yq {:?} {:?}, yk {:?}, yv {:?}, qw {:?} {:?}, kw {:?}, cos {:?}, sin {:?}, d={d}",
                self.shape(),
                self.dtype(),
                yk.map(Array::shape),
                yv.map(Array::shape),
                q_norm_w.shape(),
                q_norm_w.dtype(),
                k_norm_w.map(|w| (w.shape(), w.dtype())),
                cos.shape(),
                sin.shape(),
            )));
        };
        if v_unit_norm && yv.is_none() {
            return Err(Error::InvalidArgument(
                "fast_qkv_rms_norm_rope: v_unit_norm requires yv".into(),
            ));
        }
        let yq_in = ensure_last_contiguous(self)?;
        let yk_in = match yk {
            Some(k) => ensure_last_contiguous(k)?,
            None => yq_in.clone(),
        };
        let yv_in = match yv {
            Some(v) => ensure_last_contiguous(v)?,
            None => yq_in.clone(),
        };
        let qw_in = q_norm_w.try_contiguous()?;
        let kw_in = match k_norm_w {
            Some(kw) => kw.try_contiguous()?,
            None => qw_in.clone(),
        };
        let cos_in = cos.try_contiguous()?;
        let sin_in = sin.try_contiguous()?;
        let mut flags = 0u8;
        if traditional {
            flags |= FLAG_TRADITIONAL;
        }
        if hk > 0 {
            flags |= FLAG_EMIT_K;
        }
        if hv > 0 {
            flags |= FLAG_EMIT_V;
        }
        if v_unit_norm {
            flags |= FLAG_V_UNIT_NORM;
        }
        let total_heads = hq + hk + hv;
        let packed = Array::op(
            Prim::FastQkvRmsNormRope {
                d: d as u16,
                half_r: half_r as u16,
                flags,
                q_eps_bits: eps.0.to_bits(),
                k_eps_bits: eps.1.to_bits(),
                v_eps_bits: eps.2.to_bits(),
            },
            self.dtype(),
            vec![b, total_heads, t, d],
            self.device(),
            vec![yq_in, yk_in, yv_in, qw_in, kw_in, cos_in, sin_in],
        )?;
        let q_out = packed.try_slice(1, 0, hq)?;
        let k_out = if hk > 0 { Some(packed.try_slice(1, hq, hq + hk)?) } else { None };
        let v_out = if hv > 0 { Some(packed.try_slice(1, hq + hk, total_heads)?) } else { None };
        Ok((q_out, k_out, v_out))
    }

    /// Call-site helper for `nn/model.rs` (and `gemma4.rs` non-shared layers): runs
    /// `Prim::FastQkvRmsNormRope` when `fast`, on GPU, `!force_no_fast_fusion`,
    /// `T >= T1_QKV_NORM_ROPE_MIN_T` (`2`), and eligible shapes/dtypes; otherwise returns
    /// `Ok(None)` so the caller falls back to unfused `RmsNorm + [Alias] + Rope [+ Cast]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_fast_qkv_rms_norm_rope_if_eligible(
        &self,
        fast: bool,
        yk: &Array,
        yv: &Array,
        q_norm_w: &Array,
        k_norm_w: &Array,
        cos: &Array,
        sin: &Array,
        d: usize,
        eps: (f32, f32, f32),
        traditional: bool,
        v_unit_norm: bool,
    ) -> Result<Option<(Array, Array, Array)>> {
        if !fast
            || self.device() != Device::Gpu
            || !super::fast_norm::fast_fusion_enabled()
            || self.shape().get(1).copied().unwrap_or(0) < T1_QKV_NORM_ROPE_MIN_T
            || validate_qkv_inputs(self, Some(yk), Some(yv), q_norm_w, Some(k_norm_w), cos, sin, d, eps).is_none()
        {
            return Ok(None);
        }
        let (q, k, v) = self.try_fast_qkv_rms_norm_rope(
            Some(yk),
            Some(yv),
            q_norm_w,
            Some(k_norm_w),
            cos,
            sin,
            d,
            eps,
            traditional,
            v_unit_norm,
        )?;
        let (Some(k), Some(v)) = (k, v) else {
            return Err(Error::Internal("FastQkvRmsNormRope missing k or v slice".into()));
        };
        Ok(Some((q, k, v)))
    }

    /// Gemma 4 shared-KV layer Q-only helper (`q_norm` + `[B,T,H,D]->[B,H,T,D]` + `RoPE`), gated
    /// on `T >= T1_QKV_NORM_ROPE_MIN_T` (`2`) with unfused fallback for `T < 2`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gemma4_q_norm_rope(
        &self,
        fast: bool,
        q_norm_w: &Array,
        q_eps: f32,
        cos: &Array,
        sin: &Array,
        b: usize,
        t: usize,
        num_heads: usize,
        hd: usize,
    ) -> Result<Array> {
        if fast
            && self.device() == Device::Gpu
            && super::fast_norm::fast_fusion_enabled()
            && t >= T1_QKV_NORM_ROPE_MIN_T
            && self.shape().get(1).copied().unwrap_or(0) >= T1_QKV_NORM_ROPE_MIN_T
            && validate_qkv_inputs(self, None, None, q_norm_w, None, cos, sin, hd, (q_eps, 0.0, 0.0)).is_some()
        {
            let (q, _, _) = self.try_fast_qkv_rms_norm_rope(
                None,
                None,
                q_norm_w,
                None,
                cos,
                sin,
                hd,
                (q_eps, 0.0, 0.0),
                false,
                false,
            )?;
            return Ok(q);
        }
        rms_norm_with_w(&self.try_reshape(&[b, t, num_heads, hd])?, q_norm_w, q_eps)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos, sin, false)
    }

    /// Gemma 4 donor-layer Q/K/V with optional pre-RoPE query capture for sparse decode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gemma4_qkv_norm_rope_pre(
        &self,
        (fast, sparse): (bool, bool),
        yk: &Array,
        yv: &Array,
        q_norm_w: &Array,
        k_norm_w: &Array,
        unit_v: &Array,
        cos: &Array,
        sin: &Array,
        (b, t, num_heads, hkv, hd): (usize, usize, usize, usize, usize),
        eps: (f32, f32, f32),
    ) -> Result<(Array, Array, Array, Option<Array>)> {
        if !sparse && let Some((q, k, v)) = self.try_fast_qkv_rms_norm_rope_if_eligible(
            fast, yk, yv, q_norm_w, k_norm_w, cos, sin, hd, eps, false, true,
        )? {
            return Ok((q, k, v, None));
        }
        let q = self.try_gemma4_pre_rope(q_norm_w, eps.0, [b, t, num_heads, hd])?;
        let pre = sparse.then(|| q.clone());
        let q = q.try_rope(cos, sin, false)?;
        let k = rms_norm_with_w(&yk.try_reshape(&[b, t, hkv, hd])?, k_norm_w, eps.1)?
            .try_transpose(&[0, 2, 1, 3])?
            .try_rope(cos, sin, false)?;
        let v = yv.try_reshape(&[b, t, hkv, hd])?.try_rms_norm(unit_v, eps.2)?.try_transpose(&[0, 2, 1, 3])?;
        Ok((q, k, v, pre))
    }

    /// Normalized Gemma 4 query in head-major order.
    pub(crate) fn try_gemma4_pre_rope(&self, w: &Array, eps: f32, shape: [usize; 4]) -> Result<Array> {
        rms_norm_with_w(&self.try_reshape(&shape)?, w, eps)?.try_transpose(&[0, 2, 1, 3])
    }


}

/// Encode `Prim::FastQkvRmsNormRope` on GPU via `t1_qkv_rms_norm_rope_<dt>_<wt>` (1 simdgroup = 32
/// lanes per `(head_idx, t, b)`, 0 bytes threadgroup SRAM, 0 barriers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qkv_rms_norm_rope_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    (d, half_r, flags, q_eps_bits, k_eps_bits, v_eps_bits): (u16, u16, u8, u32, u32, u32),
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
) -> Result<usize> {
    if inputs.len() < 7 {
        return Err(Error::Internal("FastQkvRmsNormRope requires 7 inputs".into()));
    }
    let d_us = usize::from(d);
    let &[b, t, q_dim] = inputs[0].shape() else {
        return Err(Error::Internal("FastQkvRmsNormRope requires rank-3 yq".into()));
    };
    if b == 0 || t == 0 || d_us == 0 {
        return Ok(0);
    }
    let emit_k = (flags & FLAG_EMIT_K) != 0;
    let emit_v = (flags & FLAG_EMIT_V) != 0;
    let hq = q_dim / d_us;
    let hk = if emit_k { inputs[1].shape()[2] / d_us } else { 0 };
    let hv = if emit_v { inputs[2].shape()[2] / d_us } else { 0 };
    let total_heads = hq + hk + hv;
    if total_heads == 0 {
        return Ok(0);
    }

    let strides_2d = |a: &Array| -> Result<(u64, u64)> {
        let st = a.strides();
        if st.len() != 3 || st[2] != 1 || st[0] < 0 || st[1] < 0 {
            return Err(Error::Internal("FastQkvRmsNormRope requires last-axis-contiguous rank-3 inputs".into()));
        }
        Ok((st[0] as u64, st[1] as u64))
    };
    let (q_bs, q_ts) = strides_2d(&inputs[0])?;
    let (k_bs, k_ts) = strides_2d(&inputs[1])?;
    let (v_bs, v_ts) = strides_2d(&inputs[2])?;

    let kname = format!(
        "t1_qkv_rms_norm_rope_{}_{}",
        node.dtype().name(),
        inputs[3].dtype().name()
    );
    let pso = ctx.pipeline(&kname)?;
    if pso.max_total_threads_per_threadgroup() < 32 {
        return Err(Error::Internal(
            "FastQkvRmsNormRope pipeline requires at least 32 threads per threadgroup".into(),
        ));
    }

    let metal_flags = u32::from(flags & (FLAG_TRADITIONAL | FLAG_EMIT_V | FLAG_V_UNIT_NORM));
    let mut p = [0u8; 96];
    let u32s = [
        b as u32,
        t as u32,
        hq as u32,
        hk as u32,
        hv as u32,
        u32::from(d),
        u32::from(half_r),
        metal_flags,
        q_eps_bits,
        k_eps_bits,
        v_eps_bits,
        0u32,
    ];
    for (i, v) in u32s.iter().enumerate() {
        p[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in [q_bs, q_ts, k_bs, k_ts, v_bs, v_ts].iter().enumerate() {
        p[48 + 8 * i..56 + 8 * i].copy_from_slice(&v.to_ne_bytes());
    }

    enc.set_pipeline(&pso);
    for (j, input) in inputs.iter().enumerate().take(7) {
        enc.set_buffer(j, ins[j].buffer(), input.offset() * input.dtype().size());
    }
    enc.set_buffer(7, out.buffer(), 0);
    enc.set_bytes(8, &p);
    enc.dispatch_threadgroups(MTLSize::new(total_heads, t, b), MTLSize::x(32));
    Ok(1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::{Array, Device, Error};

    #[test]
    fn fast_qkv_rms_norm_rope_refuses_cpu_invalid_args_and_autodiff_verbatim() {
        let yq_cpu = Array::from_slice(&[1.0f32; 8], &[1, 1, 8], Device::Cpu).unwrap();
        let yk_cpu = Array::from_slice(&[1.0f32; 4], &[1, 1, 4], Device::Cpu).unwrap();
        let yv_cpu = Array::from_slice(&[1.0f32; 4], &[1, 1, 4], Device::Cpu).unwrap();
        let qw_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
        let kw_cpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap();
        let cos_cpu = Array::from_slice(&[1.0f32; 2], &[1, 2], Device::Cpu).unwrap();
        let sin_cpu = Array::from_slice(&[0.0f32; 2], &[1, 2], Device::Cpu).unwrap();

        let (q_node, _, _) = yq_cpu
            .try_fast_qkv_rms_norm_rope(
                Some(&yk_cpu),
                Some(&yv_cpu),
                &qw_cpu,
                Some(&kw_cpu),
                &cos_cpu,
                &sin_cpu,
                4,
                (1e-6, 1e-6, 1e-6),
                false,
                false,
            )
            .unwrap();
        match q_node.to_vec() {
            Err(Error::Unsupported(msg)) => {
                assert_eq!(msg, "FastQkvRmsNormRope is GPU-only (ExecMode::Fast)");
            }
            other => panic!("expected verbatim CPU Unsupported error, got {other:?}"),
        }

        // Invalid args: odd D, D > 512, mismatched k/kw, v_unit_norm without yv, bad cos width.
        assert!(matches!(
            yq_cpu.try_fast_qkv_rms_norm_rope(Some(&yk_cpu), None, &qw_cpu, Some(&kw_cpu), &cos_cpu, &sin_cpu, 3, (1e-6, 1e-6, 1e-6), false, false),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            yq_cpu.try_fast_qkv_rms_norm_rope(Some(&yk_cpu), None, &qw_cpu, None, &cos_cpu, &sin_cpu, 4, (1e-6, 1e-6, 1e-6), false, false),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            yq_cpu.try_fast_qkv_rms_norm_rope(Some(&yk_cpu), None, &qw_cpu, Some(&kw_cpu), &cos_cpu, &sin_cpu, 4, (1e-6, 1e-6, 1e-6), false, true),
            Err(Error::InvalidArgument(_))
        ));

        let yq_gpu = Array::from_slice(&[1.0f32; 8], &[1, 1, 8], Device::Gpu).unwrap();
        let yk_gpu = Array::from_slice(&[1.0f32; 4], &[1, 1, 4], Device::Gpu).unwrap();
        let qw_gpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();
        let kw_gpu = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();
        let cos_gpu = Array::from_slice(&[1.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        let sin_gpu = Array::from_slice(&[0.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        let err_ad = crate::grad::value_and_grad(
            |p| {
                let (q, _, _) = p[0].try_fast_qkv_rms_norm_rope(
                    Some(&yk_gpu),
                    None,
                    &qw_gpu,
                    Some(&kw_gpu),
                    &cos_gpu,
                    &sin_gpu,
                    4,
                    (1e-6, 1e-6, 1e-6),
                    false,
                    false,
                )?;
                q.try_sum_axes(&[0, 1, 2, 3], false)
            },
            std::slice::from_ref(&yq_gpu),
        )
        .unwrap_err();
        assert!(
            matches!(&err_ad, Error::Unsupported(m) if m == "autodiff requires ExecMode::Exact (T2)"),
            "unexpected autodiff error: {err_ad:?}"
        );
    }

    #[test]
    fn fast_qkv_rms_norm_rope_min_t_gate_locks_call_site_helpers_and_direct_builder() {
        let _serial = crate::alloc::fault::GPU_COUNTERS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(super::T1_QKV_NORM_ROPE_MIN_T, 2);
        let qw = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();
        let kw = Array::from_slice(&[1.0f32; 4], &[4], Device::Gpu).unwrap();

        // T = 1: call-site helpers fall back (Ok(None) / unfused Prim::Rope), while direct builder accepts T = 1.
        let yq1 = Array::from_slice(&[1.0f32; 8], &[1, 1, 8], Device::Gpu).unwrap();
        let yk1 = Array::from_slice(&[1.0f32; 4], &[1, 1, 4], Device::Gpu).unwrap();
        let yv1 = Array::from_slice(&[1.0f32; 4], &[1, 1, 4], Device::Gpu).unwrap();
        let cos1 = Array::from_slice(&[1.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        let sin1 = Array::from_slice(&[0.0f32; 2], &[1, 2], Device::Gpu).unwrap();
        assert!(
            yq1.try_fast_qkv_rms_norm_rope_if_eligible(
                true, &yk1, &yv1, &qw, &kw, &cos1, &sin1, 4, (1e-6, 1e-6, 1e-6), false, false,
            )
            .unwrap()
            .is_none()
        );
        let q_g4_t1 = yq1
            .try_gemma4_q_norm_rope(true, &qw, 1e-6, &cos1, &sin1, 1, 1, 2, 4)
            .unwrap();
        assert!(matches!(
            &*q_g4_t1.0.state(),
            crate::array::State::Pending { prim: crate::array::Prim::Rope { .. }, .. }
        ));
        let (q_direct_t1, _, _) = yq1
            .try_fast_qkv_rms_norm_rope(
                Some(&yk1), Some(&yv1), &qw, Some(&kw), &cos1, &sin1, 4, (1e-6, 1e-6, 1e-6), false, false,
            )
            .unwrap();
        assert_eq!(q_direct_t1.shape(), &[1, 2, 1, 4]);

        // T = 2 (= T1_QKV_NORM_ROPE_MIN_T): both call-site helpers emit FastQkvRmsNormRope.
        let yq2 = Array::from_slice(&[1.0f32; 16], &[1, 2, 8], Device::Gpu).unwrap();
        let yk2 = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let yv2 = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu).unwrap();
        let cos2 = Array::from_slice(&[1.0f32; 4], &[2, 2], Device::Gpu).unwrap();
        let sin2 = Array::from_slice(&[0.0f32; 4], &[2, 2], Device::Gpu).unwrap();
        let (q2, k2, v2) = yq2
            .try_fast_qkv_rms_norm_rope_if_eligible(
                true, &yk2, &yv2, &qw, &kw, &cos2, &sin2, 4, (1e-6, 1e-6, 1e-6), false, false,
            )
            .unwrap()
            .expect("T=2 must be eligible for FastQkvRmsNormRope");
        assert_eq!(q2.shape(), &[1, 2, 2, 4]);
        assert_eq!(k2.shape(), &[1, 1, 2, 4]);
        assert_eq!(v2.shape(), &[1, 1, 2, 4]);
        let q_g4_t2 = yq2
            .try_gemma4_q_norm_rope(true, &qw, 1e-6, &cos2, &sin2, 1, 2, 2, 4)
            .unwrap();
        let packed_t2 = match &*q_g4_t2.0.state() {
            crate::array::State::Pending { prim: crate::array::Prim::View, inputs } => {
                inputs[0].clone()
            }
            _ => panic!("expected View over FastQkvRmsNormRope at T=2"),
        };
        assert!(matches!(
            &*packed_t2.0.state(),
            crate::array::State::Pending { prim: crate::array::Prim::FastQkvRmsNormRope { .. }, .. }
        ));
    }

    #[test]
    fn fast_qkv_rms_norm_rope_all_9_pipelines_use_zero_threadgroup_memory() {
        let ctx = crate::context().unwrap();
        for dt in ["f32", "f16", "bf16"] {
            for wt in ["f32", "f16", "bf16"] {
                let name = format!("t1_qkv_rms_norm_rope_{dt}_{wt}");
                let pso = ctx.pipeline(&name).unwrap();
                assert_eq!(
                    pso.static_threadgroup_memory_length(),
                    0,
                    "{name} must use 0 bytes static threadgroup SRAM"
                );
                assert!(
                    pso.max_total_threads_per_threadgroup() >= 32,
                    "{name} must support at least 32 threads"
                );
            }
        }
    }
}
