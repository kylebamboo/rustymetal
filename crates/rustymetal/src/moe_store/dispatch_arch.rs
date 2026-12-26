//! Architecture-specific offloaded MoE forward helpers preserving `orig_idx` on all side tensors
//! (`gemma4` `down_exps_scale`, `lora/ffn.rs`, unfused `gpt_oss` bias, `inkling2` 2-arena `gate_up`,
//! `nemotron_h` `up`/`down`) (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.3).

#![deny(unsafe_code)]

use super::eval_node::OffloadedExpert;
use crate::lora::{LoraLayer, adapt_gathered_all, scale_input_gathered};
use crate::moe::Experts;
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Split a 2-arena fused `GateUp` `[pool, 2*I, D]` expert view into `(Gate, Up)` `[pool, I, D]`,
/// deriving `half_i = gu.dims().0 / 2` and asserting `gu.dims().0 == 2 * expected_half_i`.
pub fn split_fused_gate_up_checked(gu: &Experts, expected_half_i: usize) -> Result<(Experts, Experts)> {
    let gu_rows = gu.dims().0;
    let want = expected_half_i.checked_mul(2).ok_or_else(|| Error::Internal("offload: fused gate_up 2*I overflow".into()))?;
    if gu_rows != want || expected_half_i == 0 {
        return Err(Error::Internal(format!("offload: fused gate_up rows {gu_rows} != 2 * I ({want})")));
    }
    let half_rows = gu_rows / 2;
    match gu {
        Experts::Dense { w } => Ok((
            Experts::Dense { w: w.try_slice(1, 0, half_rows)? },
            Experts::Dense { w: w.try_slice(1, half_rows, 2 * half_rows)? },
        )),
        Experts::Gguf { w } => {
            let mut parts = w.try_split_expert_rows(&[half_rows, half_rows])?.into_iter();
            let (Some(g), Some(u)) = (parts.next(), parts.next()) else {
                return Err(Error::Internal("offload: fused gate_up split yielded < 2 parts".into()));
            };
            Ok((Experts::Gguf { w: g }, Experts::Gguf { w: u }))
        }
        _ => Err(Error::Unsupported("offload: unsupported fused gate_up variant".into())),
    }
}

fn slice_span(x: &Array, span: &std::ops::Range<usize>) -> Result<Array> {
    if span.start == 0 && span.end == x.shape()[0] { Ok(x.clone()) } else { x.try_slice(0, span.start, span.end) }
}

/// Standard `SparseMoe` (and LoRA-adapted) offloaded forward: base weights use `slot_ids`,
/// while LoRA `adapt_gathered_all` and IA³ `scale_input_gathered` use `orig_idx`.
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_moe(
    handle: &OffloadedExpert, hb: &Array, orig_idx: &Array,
    mm: MatmulImpl, mm_down: MatmulImpl, adapters: [Option<&LoraLayer>; 3],
) -> Result<Array> {
    let [gate_l, up_l, down_l] = adapters;
    let expected_i = handle.cols;
    handle.store.eval_layer(handle.phys_layer, orig_idx, &[hb], |views, slots, o_idx, span| {
        let hb_c = slice_span(hb, &span)?;
        let (g_ex, u_ex, d_ex, g_idx, u_idx, d_idx) = if views.len() == 2 {
            let (g, u) = split_fused_gate_up_checked(&views[0], expected_i)?;
            (g, u, views[1].clone(), &slots[0], &slots[0], &slots[1])
        } else {
            (views[0].clone(), views[1].clone(), views[2].clone(), &slots[0], &slots[1], &slots[2])
        };
        let a = if gate_l.is_none() && up_l.is_none() {
            Array::try_swiglu(&g_ex.forward_with(&hb_c, g_idx, mm)?, &u_ex.forward_with(&hb_c, u_idx, mm)?)?
        } else {
            let g_base = g_ex.forward_with(&hb_c, g_idx, mm)?;
            let u_base = u_ex.forward_with(&hb_c, u_idx, mm)?;
            let gu = adapt_gathered_all(vec![g_base, u_base], &hb_c, o_idx, &[gate_l, up_l])?;
            let [g, u] = gu.as_slice() else { return Err(Error::Internal("expert gate_up yields two outputs".into())); };
            Array::try_swiglu(g, u)?
        };
        let a_in = scale_input_gathered(&a, o_idx, down_l)?;
        let y_base = d_ex.forward_with(&a_in, d_idx, mm_down)?;
        if down_l.is_some() {
            let [y] = adapt_gathered_all(vec![y_base], &a_in, o_idx, &[down_l])?
                .try_into().map_err(|_| Error::Internal("expert down yields one output".into()))?;
            Ok(y)
        } else { Ok(y_base) }
    })
}

/// Gemma 4 offloaded MoE forward: base weights use `slot_ids`, `down_exps_scale` uses `orig_idx`.
pub fn run_gemma4_moe(
    handle: &OffloadedExpert, h2: &Array, orig_idx: &Array, down_exps_scale: Option<&Array>, mm: MatmulImpl,
) -> Result<Array> {
    Ok(run_gemma4_moe_tap(handle, h2, orig_idx, down_exps_scale, mm, false, false)?.0)
}

/// Gemma 4 offloaded MoE forward with optional pre-down `a_exp` capture and `stop_here` short-circuit.
pub fn run_gemma4_moe_tap(
    handle: &OffloadedExpert, h2: &Array, orig_idx: &Array,
    down_exps_scale: Option<&Array>, mm: MatmulImpl, capture_act: bool, stop_here: bool,
) -> Result<(Array, Option<Array>)> {
    let expected_i = handle.cols;
    let mut cap_a: Option<Array> = None;
    let out = handle.store.eval_layer(handle.phys_layer, orig_idx, &[h2], |views, slots, o_idx, span| {
        let h_c = slice_span(h2, &span)?;
        let (g_ex, u_ex, d_ex, g_idx, u_idx, d_idx) = if views.len() == 2 {
            let (g, u) = split_fused_gate_up_checked(&views[0], expected_i)?;
            (g, u, views[1].clone(), &slots[0], &slots[0], &slots[1])
        } else {
            (views[0].clone(), views[1].clone(), views[2].clone(), &slots[0], &slots[1], &slots[2])
        };
        let act = crate::gemma4::geglu(&g_ex.forward_with(&h_c, g_idx, mm)?, &u_ex.forward_with(&h_c, u_idx, mm)?)?;
        if capture_act {
            cap_a = Some(match cap_a.take() {
                Some(prev) => Array::try_concatenate(&[&prev, &act], 0)?,
                None => act.clone(),
            });
        }
        if stop_here { return Ok(act); }
        let mut y = d_ex.forward_with(&act, d_idx, mm)?;
        if let Some(sc) = down_exps_scale {
            let (rows_c, k_c) = (o_idx.shape()[0], o_idx.shape()[1]);
            let s_flat = sc.try_reshape(&[sc.size(), 1])?.try_take_rows(&o_idx.try_reshape(&[rows_c * k_c])?)?;
            let s3 = s_flat.try_reshape(&[rows_c, k_c, 1])?;
            let dt = y.dtype();
            y = y.try_astype(Dtype::F32)?.try_binary(&s3, BinaryOp::Mul)?.try_astype(dt)?;
        }
        Ok(y)
    })?;
    Ok((out, cap_a))
}

/// gpt-oss offloaded MoE forward: bypasses fused-bias kernels and runs unfused
/// `gather_*_matmul(&slot_ids)` + `add_expert_bias(&orig_idx)`.
#[allow(clippy::too_many_arguments)]
pub fn run_gpt_oss_moe(
    handle: &OffloadedExpert,
    hb: &Array,
    orig_idx: &Array,
    gate_bias: &Array,
    up_bias: &Array,
    down_bias: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    handle.store.eval_layer(handle.phys_layer, orig_idx, &[hb], |views, slots, o_idx, span| {
        let hb_c = slice_span(hb, &span)?;
        let g = crate::gpt_oss::add_expert_bias(&views[0].forward_with(&hb_c, &slots[0], mm)?, gate_bias, o_idx)?;
        let u = crate::gpt_oss::add_expert_bias(&views[1].forward_with(&hb_c, &slots[1], mm)?, up_bias, o_idx)?;
        let a = crate::gpt_oss::swiglu_oai(&g, &u, crate::gpt_oss::SWIGLU_OAI_ALPHA, crate::gpt_oss::SWIGLU_OAI_LIMIT)?;
        crate::gpt_oss::add_expert_bias(&views[2].forward_with(&a, &slots[2], mm)?, down_bias, o_idx)
    })
}

/// Inkling 2 offloaded MoE forward: 2-arena `FusedGateUpDown` on `slot_ids`, LoRA on `orig_idx`.
#[allow(clippy::too_many_arguments)]
pub fn run_inkling2_moe(
    handle: &OffloadedExpert,
    hb: &Array,
    orig_idx: &Array,
    im: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    adapters: [Option<&LoraLayer>; 3],
    mm: MatmulImpl,
) -> Result<Array> {
    let [gate_l, up_l, down_l] = adapters;
    let dt = hb.dtype();
    handle.store.eval_layer(handle.phys_layer, orig_idx, &[hb], |views, slots, o_idx, span| {
        let hb_c = slice_span(hb, &span)?;
        let gu = views[0].forward_with(&hb_c, &slots[0], mm)?;
        let (gate, up) = if gate_l.is_none() && up_l.is_none() {
            (gu.try_slice(-1, 0, im)?.try_astype(Dtype::F32)?, gu.try_slice(-1, im, 2 * im)?.try_astype(Dtype::F32)?)
        } else {
            let g0 = gu.try_slice(-1, 0, im)?;
            let u0 = gu.try_slice(-1, im, 2 * im)?;
            let ad = adapt_gathered_all(vec![g0, u0], &hb_c, o_idx, &[gate_l, up_l])?;
            let [ga, ua] = ad.as_slice() else { return Err(Error::Internal("inkling2 gate_up yields 2".into())); };
            (ga.try_astype(Dtype::F32)?, ua.try_astype(Dtype::F32)?)
        };
        let act = crate::inkling2::situ_f32(&gate, &up, situ_beta, situ_linear_beta)?.try_astype(dt)?;
        let act_in = scale_input_gathered(&act, o_idx, down_l)?;
        let y0 = views[1].forward_with(&act_in, &slots[1], mm)?;
        if down_l.is_some() {
            let [ya] = adapt_gathered_all(vec![y0], &act_in, o_idx, &[down_l])?
                .try_into()
                .map_err(|_| Error::Internal("inkling2 down yields 1".into()))?;
            Ok(ya)
        } else {
            Ok(y0)
        }
    })
}

/// Nemotron-H offloaded MoE forward (2-component `up` + `down`, squared-ReLU activation).
pub fn run_nemotron_h_moe(
    handle: &OffloadedExpert,
    hb: &Array,
    orig_idx: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let dt = hb.dtype();
    handle.store.eval_layer(handle.phys_layer, orig_idx, &[hb], |views, slots, _o_idx, span| {
        let hb_c = slice_span(hb, &span)?;
        let u = views[0].forward_with(&hb_c, &slots[0], mm)?.try_astype(Dtype::F32)?;
        let zero = Array::scalar(0.0, u.device())?;
        let r = u.try_binary(&zero, BinaryOp::Maximum)?;
        let act = r.try_binary(&r, BinaryOp::Mul)?.try_astype(dt)?;
        views[1].forward_with(&act, &slots[1], mm)
    })
}

/// Slice axis 0 of `x` to `span` (zero-copy passthrough when `span == 0..x.shape()[0]`).
pub(crate) fn slice_span_0(x: &Array, span: &std::ops::Range<usize>) -> Result<Array> {
    slice_span(x, span)
}

/// Consume a pre-mixer overlapped [`super::PreparedDecodeSpan`] via caller-supplied MoE closure.
pub(crate) fn eval_prepared_span<F>(prep: super::PreparedDecodeSpan, mut run_fn: F) -> Result<Array>
where
    F: FnMut(&[Experts], &[Array], &Array, std::ops::Range<usize>) -> Result<Array>,
{
    run_fn(&prep.views, &prep.slot_arrays, &prep.orig_idx, prep.span)
}
