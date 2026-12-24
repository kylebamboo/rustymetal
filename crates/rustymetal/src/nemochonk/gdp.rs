//! Native Gated DeltaProduct (`GDP-3`) mixer (`Prim::GatedDeltaProduct` T2 exact,
//! `Prim::FastGatedDeltaProduct` T1 fast) with causal depthwise `conv=4` + `SiLU`, L2-normalized
//! `q, k`, gated group norm (`num_groups == num_heads`), speculative prefix capture, and native
//! bitwise pad-token invariance (`docs/FP_CONTRACT_NEMOCHONK.md` §3).

use super::config::NemoChonkGdpConfig;
use super::lin_forward;
use crate::linear::{LinearState, conv_of_rows, l2_normalize_f32, sigmoid_f32, silu_f32, softplus_f32};
use crate::nn::Linear;
use crate::{Array, BinaryOp, CompareOp, Device, Dtype, Error, Result};

/// One `GDP-3` linear-attention mixer layer.
pub struct NemoChonkGdpLayer {
    pub cfg: NemoChonkGdpConfig,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wg: Linear,
    pub wo: Linear,
    pub ssm_alpha: Linear,
    pub ssm_beta: Linear,
    /// Pre-widened `F32` taps of `ssm_conv1d.weight` (`[conv_dim, K]`), length `K`.
    pub conv_taps: Vec<Array>,
    /// Precomputed `ssm_a = -exp(A_log)` (`F32[H]`).
    pub ssm_a: Array,
    /// `ssm_dt.bias` (`F32[H]`).
    pub dt_bias: Array,
    /// Post-recurrence gated group norm scale (`F32[H * Dv]`).
    pub ssm_norm: Array,
    /// RMSNorm epsilon (`1e-5`).
    pub eps: f32,
}

/// Native `R`-step `GatedDeltaProduct` runner (`T2 Exact` or `T1 Fast` on GPU), detaching
/// `s_next` from the packed `[state | y]` output buffer and supporting speculative prefix
/// capture (`m = 1..T-1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_with_steps(
    xp: &Array,
    kk: usize,
    q: &Array,
    k: &Array,
    v: &Array,
    alpha: &Array,
    beta: &Array,
    s0: &Array,
    t: usize,
    use_fast: bool,
    capture_steps: bool,
) -> Result<(Array, Array, Vec<LinearState>)> {
    let run = |qi: &Array, ki: &Array, vi: &Array, ai: &Array, bi: &Array| {
        if use_fast {
            Array::try_fast_gated_delta_product(qi, ki, vi, ai, bi, s0, None)
        } else {
            Array::try_gated_delta_product(qi, ki, vi, ai, bi, s0, None)
        }
    };
    let (s1, y) = run(q, k, v, alpha, beta)?;
    // Detach `s1` so caching `LinearState` never pins `[state | y]`.
    let s_next = s1.try_copy()?;
    if !capture_steps || t <= 1 {
        return Ok((s_next, y, Vec::new()));
    }
    let mut steps = Vec::with_capacity(t - 1);
    for step in 0..t - 1 {
        let m = step + 1;
        let qs = q.try_slice(1, 0, m)?;
        let ks = k.try_slice(1, 0, m)?;
        let vs = v.try_slice(1, 0, m)?;
        let as_ = alpha.try_slice(1, 0, m)?;
        let bs = beta.try_slice(1, 0, m)?;
        let (sn, _) = run(&qs, &ks, &vs, &as_, &bs)?;
        let conv_p = xp.try_slice(1, m, m + kk - 1)?.try_copy()?;
        steps.push(LinearState { conv: conv_p, s: sn.try_copy()? });
    }
    Ok((s_next, y, steps))
}

impl NemoChonkGdpLayer {
    /// Zero initial recurrent state `(conv: [B, K-1, conv_dim] dt, s: [B, H, Dv, Dk] F32)`.
    pub fn zero_state(&self, b: usize, dt: Dtype, dev: Device) -> Result<LinearState> {
        let c = &self.cfg;
        let conv = Array::scalar(0.0, dev)?
            .try_astype(dt)?
            .try_broadcast_to(&[b, c.conv_kernel - 1, c.conv_dim()])?
            .try_contiguous()?;
        let s = Array::scalar(0.0, dev)?
            .try_broadcast_to(&[b, c.num_heads, c.v_head_dim, c.k_head_dim])?
            .try_contiguous()?;
        Ok(LinearState { conv, s })
    }

    /// Build `conv_taps` (`K` arrays of `[1, 1, conv_dim]` `F32`) from a `[conv_dim, K]` `F32` weight.
    pub fn split_conv_taps(w: &Array, conv_dim: usize, kk: usize) -> Result<Vec<Array>> {
        if w.shape() != [conv_dim, kk] {
            return Err(Error::Format(format!(
                "nemochonk: ssm_conv1d weight shape {:?}, expected [{conv_dim}, {kk}]",
                w.shape()
            )));
        }
        let w32 = w.try_astype(Dtype::F32)?;
        (0..kk)
            .map(|j| w32.try_slice(1, j, j + 1)?.try_reshape(&[1, 1, conv_dim])?.try_copy())
            .collect()
    }

    /// Forward pass returning `(out [B, T, D], next_state, spec_steps)`.
    ///
    /// When `pad_mask` is `Some(mask)` (`[B, T]`, non-zero = pad token), pad rows freeze the
    /// `(K-1)`-row conv window, and native `GatedDeltaProduct` / `FastGatedDeltaProduct` skips pad
    /// `q/k/v/alpha/beta` loads/updates natively inside the token loop (preserving `S` bitwise
    /// and emitting `+0.0` for `y` and mixer output).
    pub fn forward(
        &self,
        h: &Array,
        prev: Option<&LinearState>,
        pad_mask: Option<&Array>,
        mm: crate::MatmulImpl,
        capture_steps: bool,
    ) -> Result<(Array, LinearState, Vec<LinearState>)> {
        self.cfg.validate()?;
        let &[b, t, _d] = h.shape() else {
            return Err(Error::InvalidArgument(format!(
                "gdp: expected 3-D input [B, T, D], got {:?}",
                h.shape()
            )));
        };
        if b == 0 || t == 0 {
            return Err(Error::InvalidArgument("gdp: B and T must be positive".into()));
        }
        let dev = h.device();
        let dt = h.dtype();
        let pad_bool = match pad_mask {
            None => None,
            Some(m) => {
                if m.shape() != [b, t] {
                    return Err(Error::InvalidArgument(format!(
                        "gdp: pad_mask shape {:?} must match [{b}, {t}]",
                        m.shape()
                    )));
                }
                let mask_u32 = if m.dtype() == Dtype::U32 {
                    m.clone()
                } else {
                    let zero = Array::scalar(0.0, dev)?;
                    m.try_astype(Dtype::F32)?.try_compare(&zero, CompareOp::Ne)?
                };
                Some(mask_u32)
            }
        };

        let c = &self.cfg;
        let (hn, dk, dv, r, kk) = (c.num_heads, c.k_head_dim, c.v_head_dim, c.num_householder, c.conv_kernel);
        let conv_dim = c.conv_dim();
        let q_raw = lin_forward(&self.wq, h, mm)?.try_astype(dt)?;
        let k_raw = lin_forward(&self.wk, h, mm)?.try_astype(dt)?;
        let v_raw = lin_forward(&self.wv, h, mm)?.try_astype(dt)?;
        let gate = lin_forward(&self.wg, h, mm)?;
        let a_raw = lin_forward(&self.ssm_alpha, h, mm)?;
        let b_raw = lin_forward(&self.ssm_beta, h, mm)?;

        let zero_st;
        let st = match prev {
            Some(s) => s,
            None => {
                zero_st = self.zero_state(b, dt, dev)?;
                &zero_st
            }
        };
        let qkv = Array::try_concatenate(&[&q_raw, &k_raw, &v_raw], -1)?;

        // Causal depthwise conv1d + SiLU on [q, k, v]; frozen 3-row window when padded.
        let (conv_out, conv_next, xp_opt) = if let Some(ref is_pad) = pad_bool {
            let (co, cn) = self.conv_padded(&qkv, &st.conv, is_pad, b, t, conv_dim, kk, dt, dev)?;
            (co, cn, None)
        } else {
            let xp = Array::try_concatenate(&[&st.conv, &qkv], 1)?;
            let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
            let co = conv_of_rows(&rows, &self.conv_taps, dt)?;
            let cn = xp.try_slice(1, t, t + kk - 1)?.try_copy()?;
            (co, cn, Some(xp))
        };
        let u = silu_f32(&conv_out.try_astype(Dtype::F32)?)?.try_astype(dt)?;

        let q_len = hn * dk;
        let k_len = r * q_len;
        let q_u = u.try_slice(-1, 0, q_len)?.try_reshape(&[b, t, hn, dk])?.try_astype(Dtype::F32)?;
        let k_u = u.try_slice(-1, q_len, q_len + k_len)?.try_reshape(&[b, t, r, hn, dk])?.try_astype(Dtype::F32)?;
        let v_u = u.try_slice(-1, q_len + k_len, conv_dim)?.try_reshape(&[b, t, r, hn, dv])?.try_astype(Dtype::F32)?;

        let sigma = reference::ops::rsqrt(dk as f32);
        let q_hat = l2_normalize_f32(&q_u, 1e-6)?.try_binary(&Array::scalar(sigma, dev)?, BinaryOp::Mul)?;
        let k_hat = l2_normalize_f32(&k_u, 1e-6)?;

        let x_a = a_raw.try_astype(Dtype::F32)?.try_binary(&self.dt_bias, BinaryOp::Add)?;
        let mut g = self.ssm_a.try_binary(&softplus_f32(&x_a)?, BinaryOp::Mul)?;
        if let Some(dmin) = c.decay_min
            && dmin < 0.0
        {
            g = g
                .try_binary(&Array::scalar(dmin, dev)?, BinaryOp::Maximum)?
                .try_binary(&Array::scalar(0.0, dev)?, BinaryOp::Minimum)?;
        }
        let alpha_0 = g.try_exp()?; // [B, T, H]
        // beta = R_dt(sigmoid_f32(b)), widened to F32; NO x2 multiplier.
        let beta = sigmoid_f32(&b_raw.try_astype(Dtype::F32)?)?
            .try_astype(dt)?
            .try_astype(Dtype::F32)?
            .try_reshape(&[b, t, r, hn])?;

        // Native `GatedDeltaProduct` (`Prim::GatedDeltaProduct` T2 exact; `Prim::FastGatedDeltaProduct`
        // T1 fast on GPU): single readout per token and native bitwise pad invariance.
        let use_fast = mm == crate::MatmulImpl::Fast && dev == Device::Gpu;
        let (s_next, y, spec_steps) = if let Some(ref is_pad) = pad_bool {
            let (s1, y_out) = if use_fast {
                Array::try_fast_gated_delta_product(&q_hat, &k_hat, &v_u, &alpha_0, &beta, &st.s, Some(is_pad))?
            } else {
                Array::try_gated_delta_product(&q_hat, &k_hat, &v_u, &alpha_0, &beta, &st.s, Some(is_pad))?
            };
            (s1.try_copy()?, y_out, Vec::new())
        } else {
            let xp = xp_opt.ok_or_else(|| Error::Internal("gdp: missing unpadded xp".into()))?;
            gdp_with_steps(&xp, kk, &q_hat, &k_hat, &v_u, &alpha_0, &beta, &st.s, t, use_fast, capture_steps)?
        };

        // Post-recurrence gated group norm (gate BEFORE norm; num_groups == num_heads):
        // out = group_rmsnorm(y * silu(gate), num_heads, eps) * ssm_norm.weight, then wo.
        let gate_f32 = gate.try_reshape(&[b, t, hn, dv])?.try_astype(Dtype::F32)?;
        let gated = y.try_binary(&silu_f32(&gate_f32)?, BinaryOp::Mul)?;
        let ones_dv = Array::scalar(1.0, dev)?.try_broadcast_to(&[dv])?;
        let normed = gated
            .try_rms_norm(&ones_dv, self.eps)?
            .try_reshape(&[b, t, hn * dv])?;
        let scaled = normed.try_binary(&self.ssm_norm, BinaryOp::Mul)?.try_astype(dt)?;
        let mut out = lin_forward(&self.wo, &scaled, mm)?.try_astype(dt)?;
        if let Some(ref is_pad) = pad_bool {
            let pad3 = is_pad.try_reshape(&[b, t, 1])?.try_broadcast_to(out.shape())?;
            let zero_out = Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(out.shape())?;
            out = Array::try_where(&pad3, &zero_out, &out)?;
        }
        Ok((out, LinearState { conv: conv_next, s: s_next }, spec_steps))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_padded(
        &self,
        qkv: &Array,
        conv0: &Array,
        is_pad: &Array,
        b: usize,
        t: usize,
        conv_dim: usize,
        kk: usize,
        dt: Dtype,
        dev: Device,
    ) -> Result<(Array, Array)> {
        let mut conv_cur = conv0.clone();
        let zero_row = Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, 1, conv_dim])?;
        let mut outs = Vec::with_capacity(t);
        for tau in 0..t {
            let row_tau = qkv.try_slice(1, tau, tau + 1)?;
            let pad_tau = is_pad.try_slice(1, tau, tau + 1)?.try_reshape(&[b, 1, 1])?;
            let pad_row = pad_tau.try_broadcast_to(&[b, 1, conv_dim])?;
            let row_safe = Array::try_where(&pad_row, &zero_row, &row_tau)?;
            let win = Array::try_concatenate(&[&conv_cur, &row_safe], 1)?;
            let rows = (0..kk).map(|j| win.try_slice(1, j, j + 1)).collect::<Result<Vec<_>>>()?;
            let c_tau = conv_of_rows(&rows, &self.conv_taps, dt)?;
            outs.push(Array::try_where(&pad_row, &zero_row, &c_tau)?);
            let conv_cand = win.try_slice(1, 1, kk)?;
            let pad_win = pad_tau.try_broadcast_to(&[b, kk - 1, conv_dim])?;
            conv_cur = Array::try_where(&pad_win, &conv_cur, &conv_cand)?;
        }
        let refs: Vec<&Array> = outs.iter().collect();
        let co = if refs.len() == 1 { outs.swap_remove(0) } else { Array::try_concatenate(&refs, 1)? };
        Ok((co, conv_cur.try_copy()?))
    }

    /// Collect resident arrays for weight-bytes accounting.
    pub fn arrays(&self, out: &mut Vec<Array>) {
        for l in [&self.wq, &self.wk, &self.wv, &self.wg, &self.wo, &self.ssm_alpha, &self.ssm_beta] {
            crate::mtp::lin_arrays(l, out);
        }
        out.extend(self.conv_taps.iter().cloned());
        out.push(self.ssm_a.clone());
        out.push(self.dt_bias.clone());
        out.push(self.ssm_norm.clone());
    }
}
