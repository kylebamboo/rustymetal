//! Neural-network primitive constructors: SwiGLU, softmax, norms, matmul, RoPE, and attention.

use super::{Array, AttnMask, Dtype, Prim, invalid, or_panic};
use crate::eval::fast_norm::{MAX_GEMMA4_NORM_D, MAX_MOE_TOP_K};
use crate::layout::{broadcast_shapes, collapse_batch, kv_head_stride};
use kernels::metal::{Error, Result};

/// Most rows (`B * T`) a fused norm pair takes; more rows (prefill) keep the separate ops.
pub(crate) const FAST_NORM_PAIR_MAX_ROWS: usize = 16;

/// Most rows (`B * T`) the Gemma 4 fused norm kernels take (`try_fast_gemma4_post_attn_norms`,
/// `try_fast_moe_combine_rms_norm`, `try_fast_gemma4_post_ffn_norms`, and
/// `try_fast_gemma4_combine_post_ffn_norms`): covers decode (`T = 1`) and `pp512` prefill chunks
/// up to 4096 rows without changing `FAST_NORM_PAIR_MAX_ROWS` (16) for other architectures.
pub(crate) const FAST_GEMMA4_NORM_MAX_ROWS: usize = 4096;

/// Top-level execution precision tier (`--exact` / `--t2` vs default fast production inference).
///
/// - [`ExecMode::Fast`] (Tier T1): uses Apple Silicon hardware matrix units (`simdgroup_matrix`
///   8x8, and future Metal-4 tensor ops) with fast rounding/reduction. Default for production
///   inference CLIs (`serve`, `generate`, `long-context`, `bench-*`, `eval-ppl`).
/// - [`ExecMode::Exact`] (Tier T2): pure-FMA, fixed-order, `fp contract(off)` kernels
///   guaranteeing `0-ULP` `GPU == CPU` bit-identity with `reference::ops`. Default for low-level
///   library APIs, training (`lora-train`, `dpo-train`, `full-train`, `imatrix`), and tests.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecMode {
    Fast,
    #[default]
    Exact,
}

/// Dense/GGUF matrix-multiply implementation (`LlamaModel::matmul_impl`, `--matmul exact|split-k`):
/// [`MatmulImpl::Exact`] (default, single `0..K` chain), opt-in [`MatmulImpl::SplitK`]
/// (pinned `QSEG = 256` segments folded left-to-right; `docs/FP_CONTRACT_DENSE_SPLIT_K.md`),
/// or [`MatmulImpl::Fast`] (Tier T1 hardware `simdgroup_matrix` selected by [`ExecMode::Fast`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MatmulImpl {
    #[default]
    Exact,
    SplitK,
    Fast,
}

impl MatmulImpl {
    pub fn matmul(self, a: &Array, b: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => {
                if a.dtype() == Dtype::F32 && matches!(b.dtype(), Dtype::F16 | Dtype::BF16) {
                    a.try_matmul(&b.try_astype(Dtype::F32)?)
                } else {
                    a.try_matmul(b)
                }
            }
            MatmulImpl::SplitK => {
                if a.dtype() == Dtype::F32 && matches!(b.dtype(), Dtype::F16 | Dtype::BF16) {
                    a.try_seg_matmul(&b.try_astype(Dtype::F32)?)
                } else {
                    a.try_seg_matmul(b)
                }
            }
            MatmulImpl::Fast => a.try_fast_matmul(b),
        }
    }

    pub fn matmul_f32(self, a: &Array, b: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => a.try_matmul_f32(b),
            MatmulImpl::SplitK => a.try_seg_matmul_f32(b),
            MatmulImpl::Fast => a.try_fast_matmul_f32(b),
        }
    }

    pub fn gguf_matmul(self, x: &Array, w: &crate::GgufWeight) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gguf_matmul(w),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gguf_matmul(w),
        }
    }

    pub fn gather_matmul(self, x: &Array, idx: &Array, w: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => x.try_gather_matmul(idx, w),
            MatmulImpl::SplitK => x.try_gather_seg_matmul(idx, w),
            MatmulImpl::Fast => x.try_fast_gather_matmul(idx, w),
        }
    }

    pub fn gather_matmul_f32(self, x: &Array, idx: &Array, w: &Array) -> Result<Array> {
        match self {
            MatmulImpl::Exact => x.try_gather_matmul_f32(idx, w),
            MatmulImpl::SplitK => x.try_gather_seg_matmul_f32(idx, w),
            MatmulImpl::Fast => x.try_fast_gather_matmul_f32(idx, w),
        }
    }

    pub fn gather_gguf_matmul(self, x: &Array, idx: &Array, w: &crate::GgufWeight) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gather_gguf_matmul(idx, w),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gather_gguf_matmul(idx, w),
        }
    }

    pub fn gather_gguf_swiglu(
        self,
        x: &Array,
        idx: &Array,
        gate: &crate::GgufWeight,
        up: &crate::GgufWeight,
    ) -> Result<Array> {
        match self {
            MatmulImpl::Fast => x.try_fast_gather_gguf_swiglu(idx, gate, up),
            MatmulImpl::Exact | MatmulImpl::SplitK => x.try_gather_gguf_swiglu(idx, gate, up),
        }
    }
}

impl std::str::FromStr for MatmulImpl {
    type Err = Error;
    fn from_str(s: &str) -> Result<MatmulImpl> {
        match s {
            "exact" => Ok(MatmulImpl::Exact),
            "split-k" | "split_k" => Ok(MatmulImpl::SplitK),
            _ => Err(invalid(format!("unknown matmul implementation {s:?} (expected `exact` or `split-k`)"))),
        }
    }
}

impl Array {
    /// SwiGLU, `astype(silu(gate as f32) * (up as f32), dtype)` with
    /// `silu(x) = x / (1 + exp(-x))`: one kernel, bit-identical to that graph of separate ops
    /// (see `reference::elementwise::swiglu_f32`).
    pub fn try_swiglu(gate: &Array, up: &Array) -> Result<Array> {
        gate.require_float("swiglu")?;
        if up.shape() != gate.shape() || up.dtype() != gate.dtype() || up.device() != gate.device() {
            return Err(invalid(format!(
                "swiglu needs gate and up of one shape, dtype and device: {:?} {:?} vs {:?} {:?}",
                gate.shape(),
                gate.dtype(),
                up.shape(),
                up.dtype()
            )));
        }
        Array::op(Prim::SwiGlu, gate.dtype(), gate.shape().to_vec(), gate.device(), vec![gate.try_contiguous()?, up.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_swiglu`].
    pub fn swiglu(gate: &Array, up: &Array) -> Array {
        or_panic(Array::try_swiglu(gate, up))
    }

    /// Softmax along `axis` (max-subtracted; fixed-tree max and sum; one rounding per element).
    pub fn try_softmax(&self, axis: isize) -> Result<Array> {
        self.require_float("softmax")?;
        let (ax, src) = self.axis_last(axis)?;
        let y = Array::op(Prim::Softmax, src.dtype(), src.shape().to_vec(), src.device(), vec![src])?;
        if ax + 1 == self.ndim() {
            return Ok(y);
        }
        // move the last axis back to position `ax`
        let mut perm: Vec<usize> = (0..self.ndim() - 1).collect();
        perm.insert(ax, self.ndim() - 1);
        y.try_transpose(&perm)
    }

    /// # Panics
    /// As [`Array::sum`].
    pub fn softmax(&self, axis: isize) -> Array {
        or_panic(self.try_softmax(axis))
    }

    fn check_param(&self, p: &Array, what: &str) -> Result<Array> {
        let n = self.shape().last().copied().unwrap_or(0);
        if p.shape() != [n] || p.dtype() != self.dtype() || p.device() != self.device() {
            return Err(invalid(format!(
                "{what} must be [{n}] {:?} on {:?}, got {:?} {:?} on {:?}",
                self.dtype(),
                self.device(),
                p.shape(),
                p.dtype(),
                p.device()
            )));
        }
        p.try_contiguous()
    }

    /// RMSNorm over the last axis: `(x * rsqrt(mean(x^2) + eps)) * weight`.
    pub fn try_rms_norm(&self, weight: &Array, eps: f32) -> Result<Array> {
        self.require_float("rms_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("rms_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "rms_norm weight")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::RmsNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w])
    }

    /// Tier T1 fused residual norm pair for decode rows (`ExecMode::Fast`): `self` is the sublayer output
    /// `yo [.., n]`; returns `(s, h)` with `s = R(x + R(rms_norm(yo, w1)))` and `h = R(rms_norm(s, w2))`, the
    /// two norms and the add as one dispatch (f32 weights on narrower rows norm in f32 and round once, as
    /// `RmsNorm::forward` does). The sums of squares use a 1024-thread tree, not the exact tier's 256-thread
    /// one, so values may differ from the unfused chain in the last place. The fused op is built for at most
    /// `FAST_NORM_PAIR_MAX_ROWS` (16) rows, on the GPU, when the device runs 1024-thread groups; anything else
    /// composes the separate ops (same shapes, same dtypes, the exact tier's norm).
    pub fn try_fast_norm_add_norm(&self, w1: &Array, x: &Array, w2: &Array, eps1: f32, eps2: f32) -> Result<(Array, Array)> {
        self.require_float("fast_norm_add_norm")?;
        let n = self.shape().last().copied().unwrap_or(0);
        let ok = n > 0
            && x.shape() == self.shape()
            && [w1, w2].iter().all(|w| w.shape() == [n] && (w.dtype() == self.dtype() || w.dtype() == Dtype::F32) && w2.dtype() == w1.dtype() && w.device() == self.device())
            && x.dtype() == self.dtype()
            && x.device() == self.device()
            && u32::try_from(self.size()).is_ok();
        if !ok {
            return Err(invalid(format!("fast_norm_add_norm: yo {:?} {:?}, x {:?}, weights {:?} {:?}", self.shape(), self.dtype(), x.shape(), w1.shape(), w2.shape())));
        }
        if self.device() != crate::Device::Gpu || self.size() / n > FAST_NORM_PAIR_MAX_ROWS || !crate::eval::fast_norm::fast_fusion_caps().1 {
            let norm = |a: &Array, w: &Array, e: f32| -> Result<Array> {
                if w.dtype() == a.dtype() { a.try_rms_norm(w, e) } else { a.try_astype(w.dtype())?.try_rms_norm(w, e)?.try_astype(a.dtype()) }
            };
            let s = x.try_binary(&norm(self, w1, eps1)?, crate::BinaryOp::Add)?;
            let h = norm(&s, w2, eps2)?;
            return Ok((s, h));
        }
        let mut shape = vec![2];
        shape.extend_from_slice(self.shape());
        let both = Array::op(
            Prim::FastNormAddNorm { eps1_bits: eps1.to_bits(), eps2_bits: eps2.to_bits() },
            self.dtype(),
            shape,
            self.device(),
            // dense weights: a broadcast or strided view is materialised, never read as dense
            vec![self.try_contiguous()?, w1.try_contiguous()?, x.try_contiguous()?, w2.try_contiguous()?],
        )?;
        Ok((both.try_slice(0, 0, 1)?.try_reshape(self.shape())?, both.try_slice(0, 1, 2)?.try_reshape(self.shape())?))
    }

    /// Tier T1 fused inter-block residual add + next pre-RMSNorm (`ExecMode::Fast`,
    /// `msl/fast/norm_t1.metal` `t1_attn_add_rms_norm`, `docs/FP_CONTRACT_LFM2.md` §5.3): `self` is
    /// residual `x [.., n]`, `out` is sublayer output `[.., n]`; returns `(s, h)` with `s = R(x + out)`
    /// (`0-ULP` bit-identical to `x + out`) and `h = R(rms_norm(s, w, eps))` (`<= 8 ULP` in `f32`) for
    /// at most `FAST_NORM_PAIR_MAX_ROWS` (16) rows on a 1024-thread GPU pipeline, or composes the
    /// separate `Add` + `RmsNorm` ops otherwise.
    pub fn try_fast_add_rms_norm(&self, out: &Array, w: &Array, eps: f32) -> Result<(Array, Array)> {
        self.require_float("fast_add_rms_norm")?;
        let n = self.shape().last().copied().unwrap_or(0);
        let ok = n > 0
            && self.size() > 0
            && out.shape() == self.shape()
            && out.dtype() == self.dtype()
            && out.device() == self.device()
            && w.shape() == [n]
            && (w.dtype() == self.dtype() || w.dtype() == Dtype::F32)
            && w.device() == self.device()
            && kernels::row_len(n).is_ok()
            && self.size().checked_mul(2).is_some_and(|sz| u32::try_from(sz).is_ok());
        if !ok {
            return Err(invalid(format!(
                "fast_add_rms_norm: x {:?} {:?}, out {:?} {:?}, weight {:?} {:?}",
                self.shape(),
                self.dtype(),
                out.shape(),
                out.dtype(),
                w.shape(),
                w.dtype()
            )));
        }
        if self.device() != crate::Device::Gpu
            || self.size() / n > FAST_NORM_PAIR_MAX_ROWS
            || !crate::eval::fast_norm::fast_fusion_caps().1
        {
            let s = self.try_binary(out, crate::BinaryOp::Add)?;
            let h = if w.dtype() == s.dtype() {
                s.try_rms_norm(w, eps)?
            } else {
                s.try_astype(w.dtype())?.try_rms_norm(w, eps)?.try_astype(s.dtype())?
            };
            return Ok((s, h));
        }
        let mut shape = vec![2];
        shape.extend_from_slice(self.shape());
        let both = Array::op(
            Prim::FastAddRmsNorm { eps_bits: eps.to_bits() },
            self.dtype(),
            shape,
            self.device(),
            vec![self.try_contiguous()?, out.try_contiguous()?, w.try_contiguous()?],
        )?;
        Ok((
            both.try_slice(0, 0, 1)?.try_reshape(self.shape())?,
            both.try_slice(0, 1, 2)?.try_reshape(self.shape())?,
        ))
    }

    /// Tier T1 fused single-token LFM2 gated shortconv (`ExecMode::Fast`, `docs/FP_CONTRACT_LFM2.md` §5.1):
    /// `self` is `proj [B, 1, 3*D]` (`F32`); returns `(y [B, 1, D], next [B, K-1, D])`.
    #[doc(hidden)]
    pub fn try_fast_lfm2_shortconv(&self, past: &Array, conv_w: &Array) -> Result<(Array, Array)> {
        let (b, k, d) = (
            self.shape().first().copied().unwrap_or(0),
            conv_w.shape().get(1).copied().unwrap_or(0),
            conv_w.shape().first().copied().unwrap_or(0),
        );
        crate::eval::fast_shortconv::try_fast_lfm2_shortconv(self, past, conv_w, b, k, d)
    }

    /// Tier T1 fused MoE `route_v3` sigmoid top-k (`ExecMode::Fast`, `docs/FP_CONTRACT_LFM2.md` §5.2):
    /// `self` is `logits [T, E]`; returns `idx: U32 [T, top_k]` in ascending expert-ID order.
    #[doc(hidden)]
    pub fn try_fast_moe_route_v3_topk(&self, top_k: usize, exp_probs_b: Option<&Array>) -> Result<Array> {
        crate::moe::fast_dispatch::try_fast_moe_route_v3_topk(self, top_k, exp_probs_b)
    }

    /// Tier T1 fused MoE sigmoid weight-in-registers combine (`ExecMode::Fast`, `docs/FP_CONTRACT_LFM2.md` §5.2):
    /// `self` is `y [T, top_k, D]`; returns `[T, D]`.
    #[doc(hidden)]
    pub fn try_fast_moe_combine_sigmoid(
        &self,
        logits: &Array,
        idx: &Array,
        norm: bool,
        scale: f32,
    ) -> Result<Array> {
        crate::moe::fast_dispatch::try_fast_moe_combine_sigmoid(self, logits, idx, norm, scale)
    }

    /// Tier T1 fused MoE sigmoid combine + optional shared expert + optional residual (`ExecMode::Fast`, GPU-only).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_moe_combine_sigmoid_add(
        &self,
        logits: &Array,
        idx: &Array,
        sh: Option<&Array>,
        res: Option<&Array>,
        norm: bool,
        scale: f32,
    ) -> Result<Array> {
        crate::moe::fast_dispatch::try_fast_moe_combine_sigmoid_add(self, logits, idx, sh, res, norm, scale)
    }

    /// Tier T1 fused MoE per-expert down-scale + route-weighted combine + post-FFN RMSNorm
    /// (`ExecMode::Fast`, `msl/fast/norm_t1.metal` `t1_moe_combine_rms_norm`): `self` is `d_exp [rows, top_k, d]`;
    /// returns `[rows, d]` for `rows <= FAST_GEMMA4_NORM_MAX_ROWS` (4096), `top_k <= 16`, `d <= 4096` on a 1024-thread
    /// GPU pipeline, or composes the exact unfused ops otherwise.
    pub fn try_fast_moe_combine_rms_norm(
        &self,
        w_route: &Array,
        idx: &Array,
        w_norm: &Array,
        down_scale: Option<&Array>,
        eps: f32,
    ) -> Result<Array> {
        self.require_float("fast_moe_combine_rms_norm")?;
        let (rows, top_k, d) = if self.ndim() == 3 {
            (self.shape()[0], self.shape()[1], self.shape()[2])
        } else {
            (0, 0, 0)
        };
        let ok = rows > 0
            && top_k > 0
            && d > 0
            && w_route.shape() == [rows, top_k]
            && w_route.dtype() == self.dtype()
            && w_route.device() == self.device()
            && idx.shape() == [rows, top_k]
            && idx.dtype() == Dtype::U32
            && idx.device() == self.device()
            && w_norm.shape() == [d]
            && (w_norm.dtype() == self.dtype() || w_norm.dtype() == Dtype::F32)
            && w_norm.device() == self.device()
            && down_scale.is_none_or(|ds| {
                ds.ndim() == 1 && ds.size() > 0 && ds.dtype() == Dtype::F32 && ds.device() == self.device()
            })
            && u32::try_from(self.size()).is_ok();
        if !ok {
            return Err(invalid(format!(
                "fast_moe_combine_rms_norm: d_exp {:?} {:?}, w_route {:?}, idx {:?}, w_norm {:?}",
                self.shape(),
                self.dtype(),
                w_route.shape(),
                idx.shape(),
                w_norm.shape()
            )));
        }
        if self.device() != crate::Device::Gpu
            || rows > FAST_GEMMA4_NORM_MAX_ROWS
            || top_k > MAX_MOE_TOP_K
            || d > MAX_GEMMA4_NORM_D
            || !crate::eval::fast_norm::fast_fusion_caps().1
        {
            let dt = self.dtype();
            let mut d_exp = self.clone();
            if let Some(ds) = down_scale {
                let idx_flat = idx.try_reshape(&[rows * top_k])?;
                let s_exp = ds.try_reshape(&[ds.size(), 1])?.try_take_rows(&idx_flat)?.try_reshape(&[rows, top_k, 1])?;
                d_exp = d_exp.try_astype(Dtype::F32)?.try_binary(&s_exp, crate::BinaryOp::Mul)?.try_astype(dt)?;
            }
            let combined = crate::moe::combine(w_route, &d_exp)?;
            if w_norm.dtype() == dt {
                return combined.try_rms_norm(w_norm, eps);
            }
            return combined.try_astype(w_norm.dtype())?.try_rms_norm(w_norm, eps)?.try_astype(dt);
        }
        let mut ins = vec![
            self.try_contiguous()?,
            w_route.try_contiguous()?,
            idx.try_contiguous()?,
            w_norm.try_contiguous()?,
        ];
        if let Some(ds) = down_scale {
            ins.push(ds.try_contiguous()?);
        }
        Array::op(
            Prim::FastMoeCombineRmsNorm { eps_bits: eps.to_bits() },
            self.dtype(),
            vec![rows, d],
            self.device(),
            ins,
        )
    }

    /// Tier T1 fused Gemma 4 post-attention residual norm + 3 shared-`u` pre-norms (`h_mlp`, `h2`, `r_in`)
    /// (`ExecMode::Fast`, `msl/fast/norm_t1.metal` `t1_gemma4_post_attn_norms`): `self` is
    /// `yo [.., d]`; returns `(u, h_mlp, h2, r_in)` for `rows <= FAST_GEMMA4_NORM_MAX_ROWS` (4096), `d <= 4096`
    /// on a 1024-thread GPU pipeline, or composes the exact unfused ops otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_gemma4_post_attn_norms(
        &self,
        w_post_attn: &Array,
        x: &Array,
        w_ffn: &Array,
        w_pre_ffw2: &Array,
        router_scale: &Array,
        eps1: f32,
        eps2: f32,
    ) -> Result<(Array, Array, Array, Array)> {
        self.require_float("fast_gemma4_post_attn_norms")?;
        let d = self.shape().last().copied().unwrap_or(0);
        let rows = self.size().checked_div(d).unwrap_or(0);
        let ok = d > 0
            && rows > 0
            && x.shape() == self.shape()
            && x.dtype() == self.dtype()
            && x.device() == self.device()
            && [w_post_attn, w_ffn, w_pre_ffw2].iter().all(|w| {
                w.shape() == [d]
                    && (w.dtype() == self.dtype() || w.dtype() == Dtype::F32)
                    && w.dtype() == w_post_attn.dtype()
                    && w.device() == self.device()
            })
            && router_scale.shape() == [d]
            && router_scale.dtype() == Dtype::F32
            && router_scale.device() == self.device()
            && u32::try_from(self.size()).is_ok();
        if !ok {
            return Err(invalid(format!(
                "fast_gemma4_post_attn_norms: yo {:?} {:?}, x {:?}, weights {:?} {:?} {:?}, router_scale {:?}",
                self.shape(),
                self.dtype(),
                x.shape(),
                w_post_attn.shape(),
                w_ffn.shape(),
                w_pre_ffw2.shape(),
                router_scale.shape()
            )));
        }
        if self.device() != crate::Device::Gpu
            || rows > FAST_GEMMA4_NORM_MAX_ROWS
            || d > MAX_GEMMA4_NORM_D
            || !crate::eval::fast_norm::fast_fusion_caps().1
        {
            let dev = self.device();
            let norm = |a: &Array, w: &Array, e: f32| -> Result<Array> {
                if w.dtype() == a.dtype() {
                    a.try_rms_norm(w, e)
                } else {
                    a.try_astype(w.dtype())?.try_rms_norm(w, e)?.try_astype(a.dtype())
                }
            };
            let u = x.try_binary(&norm(self, w_post_attn, eps1)?, crate::BinaryOp::Add)?;
            let h_mlp = norm(&u, w_ffn, eps2)?;
            let u2 = u.try_reshape(&[rows, d])?;
            let h2 = norm(&u2, w_pre_ffw2, eps2)?;
            let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[d])?;
            let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, reference::ops::sqrt(d as f32)), dev)?;
            let r_in = u2
                .try_astype(Dtype::F32)?
                .try_rms_norm(&unit_d_f32, eps2)?
                .try_binary(&inv_sqrt_d, crate::BinaryOp::Mul)?
                .try_binary(router_scale, crate::BinaryOp::Mul)?;
            return Ok((u, h_mlp, h2, r_in));
        }
        let k_f32 = 4 / self.dtype().size();
        let packed = Array::op(
            Prim::FastGemma4PostAttnNorms { eps1_bits: eps1.to_bits(), eps2_bits: eps2.to_bits() },
            self.dtype(),
            vec![k_f32 + 3, rows, d],
            self.device(),
            vec![
                self.try_contiguous()?,
                w_post_attn.try_contiguous()?,
                x.try_contiguous()?,
                w_ffn.try_contiguous()?,
                w_pre_ffw2.try_contiguous()?,
                router_scale.try_contiguous()?,
            ],
        )?;
        let r_in = packed.fast_bytes_view(Dtype::F32, vec![rows, d], 0)?;
        let u = packed.try_slice(0, k_f32, k_f32 + 1)?.try_reshape(self.shape())?;
        let h_mlp = packed.try_slice(0, k_f32 + 1, k_f32 + 2)?.try_reshape(self.shape())?;
        let h2 = packed.try_slice(0, k_f32 + 2, k_f32 + 3)?.try_reshape(&[rows, d])?;
        Ok((u, h_mlp, h2, r_in))
    }

    /// LayerNorm over the last axis (two-pass variance): `((x - mu) * rsqrt(var + eps)) * w + b`.
    pub fn try_layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Result<Array> {
        self.require_float("layer_norm")?;
        if self.ndim() == 0 {
            return Err(invalid("layer_norm of a 0-d array".into()));
        }
        let w = self.check_param(weight, "layer_norm weight")?;
        let b = self.check_param(bias, "layer_norm bias")?;
        let x = self.try_contiguous()?;
        Array::op(Prim::LayerNorm { eps_bits: eps.to_bits() }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, w, b])
    }

    /// # Panics
    /// If `weight` is not `[last_dim]` with the same dtype and device, or `self` is 0-d.
    pub fn rms_norm(&self, weight: &Array, eps: f32) -> Array {
        or_panic(self.try_rms_norm(weight, eps))
    }

    /// # Panics
    /// As [`Array::rms_norm`], for both `weight` and `bias`.
    pub fn layer_norm(&self, weight: &Array, bias: &Array, eps: f32) -> Array {
        or_panic(self.try_layer_norm(weight, bias, eps))
    }

    /// Matrix product `[..., M, K] @ [..., K, N] -> [..., M, N]` (batch dims broadcast).
    /// Each output is one FMA chain in k order (T2); transposed/strided operands are used in
    /// place (e.g. `x.matmul(&w.t())` does not copy `w`).
    pub fn try_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::Matmul)
    }

    /// Mixed-output matrix product `(T_w, T_w) -> F32` (`T_w in {F32, BF16, F16}`): identical
    /// single `f32` FMA chain as [`Array::try_matmul`], stored directly as `Dtype::F32` without
    /// intermediate rounding to `T_w` (`docs/FP_CONTRACT_GGUF_F32_RESIDUAL.md`).
    pub fn try_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::Matmul)
    }

    /// Opt-in segmented split-K matrix product `[..., M, K] @ [..., K, N] -> [..., M, N]`:
    /// each output partitions `0..K` into `QSEG = 256`-element FMA chains from `+0.0` and folds
    /// them left-to-right in ascending segment order (`reference::linalg::seg_dot`,
    /// `docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_seg_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::SegMatmul)
    }

    /// Mixed-output segmented split-K matrix product `(T_w, T_w) -> F32`
    /// (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    pub fn try_seg_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::SegMatmul)
    }

    /// Tier T1 fast matrix product (`ExecMode::Fast`, hardware `simdgroup_matrix` on GPU).
    pub fn try_fast_matmul(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, self.dtype(), Prim::FastMatmul)
    }

    /// Tier T1 fast mixed-output matrix product `(T_w, T_w) -> F32` (`ExecMode::Fast`).
    pub fn try_fast_matmul_f32(&self, other: &Array) -> Result<Array> {
        self.matmul_out(other, Dtype::F32, Prim::FastMatmul)
    }

    fn matmul_out(&self, other: &Array, out_dt: Dtype, prim: Prim) -> Result<Array> {
        self.require_float("matmul")?;
        let mixed_fast_w16 = prim == Prim::FastMatmul
            && self.dtype() == Dtype::F32
            && matches!(other.dtype(), Dtype::F16 | Dtype::BF16)
            && out_dt == Dtype::F32;
        if (!mixed_fast_w16 && self.dtype() != other.dtype()) || self.device() != other.device() {
            return Err(invalid(format!(
                "matmul inputs are {:?} on {:?} and {:?} on {:?}",
                self.dtype(),
                self.device(),
                other.dtype(),
                other.device()
            )));
        }
        let (an, bn) = (self.ndim(), other.ndim());
        if an < 2 || bn < 2 {
            return Err(invalid(format!("matmul needs rank >= 2 operands, got {:?} and {:?}", self.shape(), other.shape())));
        }
        let (m, k) = (self.shape()[an - 2], self.shape()[an - 1]);
        let (k2, n) = (other.shape()[bn - 2], other.shape()[bn - 1]);
        if k != k2 {
            return Err(invalid(format!("matmul inner dims differ: {:?} @ {:?}", self.shape(), other.shape())));
        }
        if bn == 2 && an > 2 && self.is_row_major() {
            // A batch-shared 2-D weight: one [rows, K] @ [K, N] matmul over the flattened rows
            // of a row-major activation. Forward bits are unchanged (each output is the same
            // K-order FMA chain); the weight's gradient becomes one chain over all rows instead
            // of per-batch matmuls + a batch reduce (docs/FP_CONTRACT.md, autodiff).
            let rows = self.size() / k.max(1);
            let out_shape = [&self.shape()[..an - 1], &[n]].concat();
            return self.try_reshape(&[rows, k])?.matmul_out(other, out_dt, prim)?.try_reshape(&out_shape);
        }
        let batch = broadcast_shapes(&self.shape()[..an - 2], &other.shape()[..bn - 2])?;
        let operand = |x: &Array, r: usize, c: usize| -> Result<Array> {
            let v = x.try_broadcast_to(&[batch.clone(), vec![r, c]].concat())?;
            let nb = batch.len();
            if collapse_batch(&v.shape()[..nb], &v.strides()[..nb]).is_some() { Ok(v) } else { Ok(v.try_contiguous()?) }
        };
        let (a, b) = (operand(self, m, k)?, operand(other, k, n)?);
        let out_shape = [batch.clone(), vec![m, n]].concat();
        Array::op(prim, out_dt, out_shape, self.device(), vec![a, b])
    }

    /// # Panics
    /// On rank < 2, mismatched inner dims, non-broadcastable batches, or dtype/device mismatch.
    pub fn matmul(&self, other: &Array) -> Array {
        or_panic(self.try_matmul(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn matmul_f32(&self, other: &Array) -> Array {
        or_panic(self.try_matmul_f32(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn seg_matmul(&self, other: &Array) -> Array {
        or_panic(self.try_seg_matmul(other))
    }

    /// # Panics
    /// As [`Array::matmul`].
    pub fn seg_matmul_f32(&self, other: &Array) -> Array {
        or_panic(self.try_seg_matmul_f32(other))
    }

    /// Rotary position embedding over the last two axes `[..., T, D]`, using f32 `cos`/`sin`
    /// tables of shape `[T, dims/2]` (see [`crate::rope_tables`]). The first `dims` features
    /// are rotated in pairs, `(i, i + dims/2)` or, if `traditional`, `(2i, 2i+1)`; the rest
    /// pass through. Computes in f32, stores in `self`'s dtype.
    pub fn try_rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Result<Array> {
        self.require_float("rope")?;
        let nd = self.ndim();
        if nd < 2 {
            return Err(invalid(format!("rope needs [..., T, D], got {:?}", self.shape())));
        }
        let (t, d) = (self.shape()[nd - 2], self.shape()[nd - 1]);
        for (name, tab) in [("cos", cos), ("sin", sin)] {
            if tab.ndim() != 2 || tab.shape()[0] != t || tab.dtype() != Dtype::F32 || tab.device() != self.device() {
                return Err(invalid(format!(
                    "rope {name} table must be F32 [{t}, dims/2] on {:?}, got {:?} {:?} on {:?}",
                    self.device(),
                    tab.shape(),
                    tab.dtype(),
                    tab.device()
                )));
            }
        }
        if cos.shape() != sin.shape() || 2 * cos.shape()[1] > d {
            return Err(invalid(format!("rope tables {:?}/{:?} do not fit feature dim {d}", cos.shape(), sin.shape())));
        }
        let x = self.try_contiguous()?;
        Array::op(Prim::Rope { traditional }, x.dtype(), x.shape().to_vec(), x.device(), vec![x, cos.try_contiguous()?, sin.try_contiguous()?])
    }

    /// # Panics
    /// As [`Array::try_rope`].
    pub fn rope(&self, cos: &Array, sin: &Array, traditional: bool) -> Array {
        or_panic(self.try_rope(cos, sin, traditional))
    }

    /// Fused scaled dot-product attention, bit-identical to
    /// `softmax((q @ k^T) * scale + mask) @ v` built from the individual ops (see
    /// `reference::attention`). `q`: [B, H, Tq, D]; `k`, `v`: [B, Hkv, Tk, D] with H a multiple
    /// of Hkv (grouped-query attention); D <= 512.
    pub fn try_attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Result<Array> {
        q.require_float("attention")?;
        let same = |a: &Array| crate::kvcache::operand_ok(q, k, a);
        if q.ndim() != 4 || !same(k) || !same(v) {
            return Err(invalid(format!(
                "attention needs rank-4 q/k/v on one device, k/v of q's dtype (or 16-bit under f32 q), got {:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let (qs, ks) = (q.shape(), k.shape());
        let (b, h, tq, d) = (qs[0], qs[1], qs[2], qs[3]);
        let hkv = ks[1];
        if ks[0] != b || ks[3] != d || v.shape() != ks || hkv == 0 || h % hkv != 0 || d > 512 || !scale.is_finite() {
            return Err(invalid(format!(
                "attention shapes q {qs:?}, k {ks:?}, v {:?}: need k == v == [B, Hkv, Tk, D], H % Hkv == 0, D <= 512, finite scale",
                v.shape()
            )));
        }
        kernels::row_len(ks[2])?;
        // the GPU computes query positions offset + i in uint; keep them exact
        if let AttnMask::Causal { offset, .. } = mask
            && u64::from(offset) + tq as u64 > u64::from(u32::MAX)
        {
            return Err(invalid(format!("attention mask offset {offset} + Tq {tq} exceeds 2^32-1")));
        }
        Array::op(
            Prim::Attention { scale_bits: scale.to_bits(), mask },
            q.dtype(),
            qs.to_vec(),
            q.device(),
            {
                // K/V may stay views of a cache buffer (heads spaced apart, rows contiguous)
                let hs = |a: &Array| kv_head_stride(a.shape(), a.strides());
                let (k, v) = match (hs(k), hs(v)) {
                    (Some(a), Some(b)) if a == b && k.strides() == v.strides() => (k.clone(), v.clone()),
                    _ => (k.try_contiguous()?, v.try_contiguous()?),
                };
                vec![q.try_contiguous()?, k, v]
            },
        )
    }

    /// # Panics
    /// As [`Array::try_attention`].
    pub fn attention(q: &Array, k: &Array, v: &Array, scale: f32, mask: AttnMask) -> Array {
        or_panic(Array::try_attention(q, k, v, scale, mask))
    }
}
