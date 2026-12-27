//! Optimizer safetensors serialization, master/leaf packing, and single-step LEGO + 65-way KL
//! forward/backward/AdamW update helper for [`super::trainer`].

use super::forward::{OpenLayerParams, forward_with_extent_overlay};
use super::loss::{
    MARGIN_M, combine_total_loss_f32, extent_lm_nll_loss_chunked, kl65_loss_chunked,
    lego_anchor_match_loss, lego_anchor_router_js_loss, lego_margin_loss,
};
use super::rmtc::RmtcRecord;
use super::trainer::{ExtentStepOptions, update_lfm2_exp_probs_b_host};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::safetensors::{SafeTensors, encode_raw_safetensors};
use crate::{Array, BinaryOp, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn flatten_trainable_masters_and_leaves(
    layers: &BTreeMap<usize, OpenLayerParams>,
) -> Result<(Vec<Array>, Vec<Array>, Vec<Dtype>)> {
    let mut masters = Vec::new();
    let mut leaves = Vec::new();
    let mut dtypes = Vec::new();
    for op in layers.values() {
        let mut lvs = Vec::new();
        op.push_trainable_leaves(&mut lvs);
        for lv in lvs {
            dtypes.push(lv.dtype());
            masters.push(if lv.dtype() == Dtype::F32 {
                lv.try_copy()?
            } else {
                lv.try_astype(Dtype::F32)?
            });
            leaves.push(lv);
        }
    }
    let refs: Vec<&Array> = masters.iter().collect();
    crate::eval(&refs)?;
    Ok((masters, leaves, dtypes))
}

pub(super) fn rebuild_overlay_from_leaves(
    template: &BTreeMap<usize, OpenLayerParams>,
    leaves: &[Array],
) -> Result<BTreeMap<usize, OpenLayerParams>> {
    let mut out = BTreeMap::new();
    let mut pos = 0usize;
    for (&l, op) in template {
        let router_w = leaves[pos].clone();
        let router_b = leaves[pos + 1].clone();
        pos += 2;
        let down_exps_scale = if op.down_exps_scale.is_some() {
            let s = leaves[pos].clone();
            pos += 1;
            Some(s)
        } else {
            None
        };
        let gate = leaves[pos].clone();
        let up = leaves[pos + 1].clone();
        let down = leaves[pos + 2].clone();
        pos += 3;
        out.insert(
            l,
            OpenLayerParams {
                layer: l,
                delta_e: op.delta_e,
                router_w,
                router_b,
                down_exps_scale,
                exp_probs_b: op.exp_probs_b.clone(),
                gate,
                up,
                down,
            },
        );
    }
    Ok(out)
}

/// Serialize F32 AdamW masters + `m`/`v` (strictly omitting off-tape `exp_probs_b`).
pub(super) fn encode_optim_safetensors(opt: &AdamW, masters: &[Array]) -> Result<(Vec<u8>, String)> {
    let (ms, vs) = opt.moments();
    let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_f32 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, a: &Array| -> Result<()> {
        let v = a.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for f in v {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        out.push((name, "F32".into(), a.shape().to_vec(), bytes));
        Ok(())
    };
    let mut step_bytes = Vec::with_capacity(4);
    step_bytes.extend_from_slice(&opt.steps().to_le_bytes());
    owned.push(("adamw.step".into(), "U32".into(), vec![1], step_bytes));
    for (i, (m, (v, p))) in ms.iter().zip(vs.iter().zip(masters.iter())).enumerate() {
        push_f32(&mut owned, format!("p.{i}"), p)?;
        push_f32(&mut owned, format!("m.{i}"), m)?;
        push_f32(&mut owned, format!("v.{i}"), v)?;
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let bytes = encode_raw_safetensors(&refs, &[])?;
    let sha = crate::sha256::format_hex(&crate::sha256::sha256(&bytes));
    Ok((bytes, sha))
}

pub(super) fn load_optim_safetensors(
    path: &Path,
    expected_count: usize,
    lr: f32,
    weight_decay: f32,
    device: Device,
) -> Result<(AdamW, Vec<Array>)> {
    let st = match device {
        Device::Cpu => SafeTensors::open_with_buffer_limit(path, device, 1 << 30)?,
        Device::Gpu => SafeTensors::open(path, device)?,
    };
    let t = st.get("adamw.step")?.to_bits()?.first().copied().unwrap_or(0);
    let mut masters = Vec::with_capacity(expected_count);
    let mut ms = Vec::with_capacity(expected_count);
    let mut vs = Vec::with_capacity(expected_count);
    for i in 0..expected_count {
        masters.push(st.get(&format!("p.{i}"))?.try_copy()?);
        ms.push(st.get(&format!("m.{i}"))?.try_copy()?);
        vs.push(st.get(&format!("v.{i}"))?.try_copy()?);
    }
    let refs: Vec<&Array> = masters.iter().chain(&ms).chain(&vs).collect();
    crate::eval(&refs)?;
    let opt = AdamW::from_state(t, ms, vs, lr, 0.9, 0.999, 1e-8, weight_decay, None, None)?;
    Ok((opt, masters))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_one_optim_step(
    model: &LlamaModel,
    open_layers: &mut BTreeMap<usize, OpenLayerParams>,
    masters: &mut Vec<Array>,
    leaves: &mut Vec<Array>,
    leaf_dtypes: &[Dtype],
    opt: &mut AdamW,
    full_tokens: &[u32],
    h_start: Option<(&Array, usize)>,
    sup_pos: &[u32],
    records: &[RmtcRecord],
    target_layers: &[usize],
    probe_tokens: &[Vec<u32>],
    anchor_h: &[Array],
    anchor_routes: &[Vec<(Array, Array)>],
    opts: &ExtentStepOptions,
) -> Result<(f32, f32, f32)> {
    let dev = model.device;
    let inp_tokens = &full_tokens[..full_tokens.len() - 1];
    let tgt_ids: Vec<u32> = sup_pos.iter().map(|&p| full_tokens[p as usize + 1]).collect();
    let sup_idx = Array::from_indices(sup_pos, &[sup_pos.len()], dev)?;
    let template = open_layers.clone();
    let (kl_cell, mg_cell, an_cell, cap_idx_cell) = (
        std::cell::RefCell::new(None::<Array>),
        std::cell::RefCell::new(None::<Array>),
        std::cell::RefCell::new(None::<Array>),
        std::cell::RefCell::new(Vec::<(usize, usize, usize, Array)>::new()),
    );

    let (loss_val, grads) = crate::grad::value_and_grad(
        |p| {
            let ov = rebuild_overlay_from_leaves(&template, p)?;
            let (h_doc, caps_doc, _) =
                forward_with_extent_overlay(model, inp_tokens, h_start, &ov, target_layers, false)?;
            let h_sup = h_doc.try_take_rows(&sup_idx)?;
            let l_kl = kl65_loss_chunked(model, &h_sup, records)?;
            let l_lm = extent_lm_nll_loss_chunked(model, &h_sup, &tgt_ids)?;

            let mut margin_sum: Option<Array> = None;
            let mut lfm2_caps = Vec::new();
            for cap in &caps_doc {
                let m = lego_margin_loss(&cap.raw_logits_f32, cap.e_core, cap.top_k, MARGIN_M)?;
                margin_sum = Some(match margin_sum {
                    None => m,
                    Some(prev) => prev.try_binary(&m, BinaryOp::Add)?,
                });
                lfm2_caps.push((cap.layer, cap.e_core, cap.top_k, cap.idx.clone()));
            }
            let l_margin = match margin_sum {
                Some(s) => s.try_binary(&Array::scalar(caps_doc.len() as f32, dev)?, BinaryOp::Div)?,
                None => Array::scalar(0.0, dev)?,
            };

            let mut match_sum: Option<Array> = None;
            let mut router_sum: Option<Array> = None;
            let mut router_terms = 0usize;
            for (pi, ptoks) in probe_tokens.iter().enumerate() {
                let (hp, pcaps, _) =
                    forward_with_extent_overlay(model, ptoks, None, &ov, target_layers, false)?;
                let hp_norm = model.norm_hidden_for_logits(&hp)?;
                let lm = lego_anchor_match_loss(&hp_norm, &anchor_h[pi])?;
                match_sum = Some(match match_sum {
                    None => lm,
                    Some(prev) => prev.try_binary(&lm, BinaryOp::Add)?,
                });
                for (ci, cap) in pcaps.iter().enumerate() {
                    let (ref idx_a, ref w_a) = anchor_routes[pi][ci];
                    let e_tot = cap.raw_logits_f32.shape()[1];
                    let lr = lego_anchor_router_js_loss(&cap.idx, &cap.weights_f32, idx_a, w_a, e_tot)?;
                    router_sum = Some(match router_sum {
                        None => lr,
                        Some(prev) => prev.try_binary(&lr, BinaryOp::Add)?,
                    });
                    router_terms += 1;
                }
            }
            let l_match = match match_sum {
                Some(s) => s.try_binary(&Array::scalar(probe_tokens.len() as f32, dev)?, BinaryOp::Div)?,
                None => Array::scalar(0.0, dev)?,
            };
            let l_router = match router_sum {
                Some(s) => s.try_binary(&Array::scalar(router_terms.max(1) as f32, dev)?, BinaryOp::Div)?,
                None => Array::scalar(0.0, dev)?,
            };
            let total = combine_total_loss_f32(
                &l_kl,
                &l_margin,
                &l_lm,
                &l_match,
                &l_router,
                opts.lambda_margin,
                opts.lambda_feat,
                opts.lambda_router,
            )?;
            let l_anc = l_lm
                .try_binary(
                    &Array::scalar(opts.lambda_feat, dev)?.try_binary(&l_match, BinaryOp::Mul)?,
                    BinaryOp::Add,
                )?
                .try_binary(
                    &Array::scalar(opts.lambda_router, dev)?.try_binary(&l_router, BinaryOp::Mul)?,
                    BinaryOp::Add,
                )?;
            *kl_cell.borrow_mut() = Some(l_kl);
            *mg_cell.borrow_mut() = Some(l_margin);
            *an_cell.borrow_mut() = Some(l_anc);
            *cap_idx_cell.borrow_mut() = lfm2_caps;
            Ok(total)
        },
        leaves,
    )?;

    let grads_f32: Vec<Array> = grads
        .into_iter()
        .map(|g| if g.dtype() == Dtype::F32 { Ok(g) } else { g.try_astype(Dtype::F32) })
        .collect::<Result<_>>()?;
    let new_masters = opt.step(masters, &grads_f32)?;
    let new_leaves: Vec<Array> = new_masters
        .iter()
        .zip(leaf_dtypes)
        .map(|(m, &dt)| if dt == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(dt) })
        .collect::<Result<_>>()?;

    let kl_arr = kl_cell.into_inner().ok_or_else(|| Error::Internal("missing kl scalar".into()))?;
    let mg_arr = mg_cell.into_inner().ok_or_else(|| Error::Internal("missing margin scalar".into()))?;
    let an_arr = an_cell.into_inner().ok_or_else(|| Error::Internal("missing anchor scalar".into()))?;
    let lfm2_caps = cap_idx_cell.into_inner();
    let mut to_eval: Vec<&Array> = vec![&loss_val, &kl_arr, &mg_arr, &an_arr];
    to_eval.extend(new_masters.iter());
    to_eval.extend(new_leaves.iter());
    for (_, _, _, idx) in &lfm2_caps {
        to_eval.push(idx);
    }
    crate::eval(&to_eval)?;

    let tot_f = loss_val.to_vec()?.first().copied().unwrap_or(f32::NAN);
    let kl_f = kl_arr.to_vec()?.first().copied().unwrap_or(f32::NAN);
    let mg_f = mg_arr.to_vec()?.first().copied().unwrap_or(f32::NAN);
    let an_f = an_arr.to_vec()?.first().copied().unwrap_or(f32::NAN);
    if !tot_f.is_finite() || !kl_f.is_finite() || !mg_f.is_finite() || !an_f.is_finite() {
        let (h_chk, caps_chk, _) =
            forward_with_extent_overlay(model, inp_tokens, h_start, open_layers, target_layers, false)?;
        for cap in &caps_chk {
            crate::eval(&[&cap.raw_logits_f32])?;
            if cap.raw_logits_f32.to_vec()?.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidArgument(
                    "extent step: non-finite router logit or lm_head logit".into(),
                ));
            }
        }
        let h_sup_chk = model.norm_hidden_for_logits(&h_chk.try_take_rows(&sup_idx)?)?;
        let logits_chk = model
            .head_post()
            .apply(&model.head_linear().forward(&h_sup_chk)?)?
            .try_astype(Dtype::F32)?;
        crate::eval(&[&logits_chk])?;
        if logits_chk.to_vec()?.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "extent step: non-finite router logit or lm_head logit".into(),
            ));
        }
        return Err(Error::InvalidArgument("extent step: non-finite loss".into()));
    }

    *masters = new_masters;
    *leaves = new_leaves;
    *open_layers = rebuild_overlay_from_leaves(open_layers, leaves)?;

    // Post-forward off-tape `exp_probs_b.extent` update on LFM2 (`ΔE > 1` updates; `ΔE == 1` pinned +0.0).
    for (layer, e_core, top_k, idx) in lfm2_caps {
        if let Some(op) = open_layers.get_mut(&layer)
            && let Some(ref epb) = op.exp_probs_b
        {
            let cur = epb.try_astype(Dtype::F32)?.to_vec()?;
            let routed = idx.to_bits()?;
            let next_v = update_lfm2_exp_probs_b_host(&cur, &routed, e_core, top_k, inp_tokens.len())?;
            let next_arr = Array::from_slice(&next_v, &[next_v.len()], dev)?;
            crate::eval(&[&next_arr])?;
            op.exp_probs_b = Some(next_arr);
        }
    }

    Ok((kl_f, mg_f, an_f))
}

pub(super) fn array_raw_le_bytes(a: &Array) -> Result<Vec<u8>> {
    let c = a.try_contiguous()?;
    match c.dtype() {
        Dtype::F32 => {
            let v = c.to_vec()?;
            let mut out = Vec::with_capacity(v.len() * 4);
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 | Dtype::F16 => {
            let bits = c.to_bits()?;
            let mut out = Vec::with_capacity(bits.len() * 2);
            for w in bits {
                out.extend_from_slice(&(w as u16).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Error::Unsupported(format!("unsupported RMSTREAM array dtype {other:?}"))),
    }
}
