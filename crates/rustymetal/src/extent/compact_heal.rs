//! T2 `ExecMode::Exact` REAP collection and `--heal` anchor-distillation, local `imatrix`,
//! quantization seal, and T0 Core-drift exit-30 rollback for [`super::compact`].

use super::compact::{
    CompactLayerStats, CompactOutcome, ExtentCompactOptions, accumulate_extent_reap_step_t0,
};
use super::compact_io::{
    CompactPlan, LayerPlan, build_compacted_metadata, find_tensor, write_compacted_extent_gguf,
};
use super::exam::{CoreDriftReport, evaluate_core_drift_t0};
use super::format::{ExtentTensorKind, ExtentTensorPayload};
use super::forward::{OpenLayerParams, forward_with_extent_overlay};
use super::loss::{kl65_loss_chunked, lego_anchor_match_loss, lego_anchor_router_js_loss};
use super::receipt::{CompactReceipt, EXIT_OK, EXIT_ROLLED_BACK};
use super::rmtc::{RMTC_K_TOP, build_rmtc_records_from_logits};
use super::seal::{
    LocalImatrixStats, SealQuantPolicy, collect_local_staging_imatrix, seal_type_uses_imatrix,
};
use super::trainer::update_lfm2_exp_probs_b_host;
use super::trainer_io::{flatten_trainable_masters_and_leaves, rebuild_overlay_from_leaves};
use super::{open_nofollow_regular, read_exact_at_file};
use crate::gguf::{self, GgmlType};
use crate::gguf_write::TensorSpec;
use crate::moe::Experts;
use crate::nn::LlamaModel;
use crate::offload::OffloadWeightFormat;
use crate::optim::AdamW;
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Device, Dtype, Error, GgufWeight, MatmulImpl, Result};
use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

fn dequant_raw_to_bf16(raw: &[u8], ty: GgmlType, shape: &[usize], dev: Device) -> Result<Array> {
    match ty {
        GgmlType::NVFP4 => Err(Error::Unsupported(
            "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
        )),
        GgmlType::BF16 => {
            let bits: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
            Array::from_bits16(&bits, shape, Dtype::BF16, dev)
        }
        GgmlType::F16 => {
            let bits: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
            Array::from_bits16(&bits, shape, Dtype::F16, dev)?
                .try_astype(Dtype::F32)?
                .try_astype(Dtype::BF16)
        }
        GgmlType::F32 => {
            let vals: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            Array::from_slice(&vals, shape, dev)?.try_astype(Dtype::BF16)
        }
        other => {
            let Some(OffloadWeightFormat::Gguf(fmt)) = OffloadWeightFormat::from_ggml_type(other)
            else {
                return Err(Error::Unsupported(format!(
                    "extent compact: unsupported expert dtype {}",
                    other.name()
                )));
            };
            GgufWeight::from_blocks(raw, fmt, shape, dev)?
                .try_dequantize(Dtype::F32)?
                .try_astype(Dtype::BF16)
        }
    }
}

fn read_control_f32(
    files: &mut [File],
    plan: &CompactPlan,
    lp: &LayerPlan,
    indices: &[usize],
    kind: ExtentTensorKind,
    elems: usize,
    zero_if_missing: bool,
) -> Result<Vec<f32>> {
    let stride = elems * 4;
    let mut tmp = vec![0u8; stride];
    let mut vals = Vec::with_capacity(indices.len() * elems);
    for &c in indices {
        let (in_idx, local_e) = lp.resolve_candidate(c)?;
        let inp = &plan.inputs[in_idx];
        match find_tensor(&inp.header, lp.layer, kind) {
            Some(t) => {
                read_exact_at_file(&mut files[in_idx], t.file_offset + (local_e as u64) * (stride as u64), &mut tmp, &inp.path)?;
                vals.extend(tmp.as_chunks::<4>().0.iter().map(|ch| f32::from_le_bytes(*ch)));
            }
            None if zero_if_missing => vals.extend(std::iter::repeat_n(0.0_f32, elems)),
            None => {
                return Err(Error::Format(format!(
                    "extent compact: missing {:?} in {} at blk.{}",
                    kind, inp.path.display(), lp.layer
                )));
            }
        }
    }
    Ok(vals)
}

#[allow(clippy::too_many_arguments)]
fn read_experts_bf16(
    files: &mut [File],
    plan: &CompactPlan,
    lp: &LayerPlan,
    indices: &[usize],
    kind: ExtentTensorKind,
    ty: GgmlType,
    k_in: usize,
    n_out: usize,
    dev: Device,
) -> Result<Array> {
    let stride = TensorSpec { name: String::new(), ty, dims: vec![k_in, n_out, 1] }.nbytes()?;
    let (mut tmp, mut raw_all) = (vec![0u8; stride], Vec::with_capacity(indices.len().saturating_mul(stride)));
    for &c in indices {
        let (in_idx, local_e) = lp.resolve_candidate(c)?;
        let inp = &plan.inputs[in_idx];
        let t = find_tensor(&inp.header, lp.layer, kind).ok_or_else(|| {
            Error::Format(format!("extent compact: missing {:?} in {} at blk.{}", kind, inp.path.display(), lp.layer))
        })?;
        read_exact_at_file(&mut files[in_idx], t.file_offset + (local_e as u64) * (stride as u64), &mut tmp, &inp.path)?;
        raw_all.extend_from_slice(&tmp);
    }
    dequant_raw_to_bf16(&raw_all, ty, &[indices.len(), n_out, k_in], dev)
}

#[allow(clippy::too_many_arguments)]
fn read_fused_gate_up_bf16(
    files: &mut [File],
    plan: &CompactPlan,
    lp: &LayerPlan,
    indices: &[usize],
    ty: GgmlType,
    k_in: usize,
    n2_out: usize,
    dev: Device,
) -> Result<(Array, Array)> {
    if !n2_out.is_multiple_of(2) || n2_out == 0 {
        return Err(Error::Format(format!("extent compact: fused gate_up dim {n2_out} invalid at blk.{}", lp.layer)));
    }
    let half_n = n2_out / 2;
    let stride = TensorSpec { name: String::new(), ty, dims: vec![k_in, n2_out, 1] }.nbytes()?;
    let half = stride / 2;
    let (mut tmp, mut g_raw, mut u_raw) = (vec![0u8; stride], Vec::with_capacity(indices.len() * half), Vec::with_capacity(indices.len() * half));
    for &c in indices {
        let (in_idx, local_e) = lp.resolve_candidate(c)?;
        let inp = &plan.inputs[in_idx];
        let t = find_tensor(&inp.header, lp.layer, ExtentTensorKind::GateUpExps).ok_or_else(|| {
            Error::Format(format!("extent compact: missing GateUpExps in {} at blk.{}", inp.path.display(), lp.layer))
        })?;
        read_exact_at_file(&mut files[in_idx], t.file_offset + (local_e as u64) * (stride as u64), &mut tmp, &inp.path)?;
        g_raw.extend_from_slice(&tmp[..half]);
        u_raw.extend_from_slice(&tmp[half..]);
    }
    Ok((
        dequant_raw_to_bf16(&g_raw, ty, &[indices.len(), half_n, k_in], dev)?,
        dequant_raw_to_bf16(&u_raw, ty, &[indices.len(), half_n, k_in], dev)?,
    ))
}

fn load_overlay_from_plan(
    plan: &CompactPlan,
    kept_opt: Option<&BTreeMap<u32, Vec<usize>>>,
    dev: Device,
) -> Result<BTreeMap<usize, OpenLayerParams>> {
    let mut files: Vec<File> = plan.inputs.iter().map(|i| open_nofollow_regular(&i.path)).collect::<Result<_>>()?;
    let mut out = BTreeMap::new();
    for lp in &plan.layers {
        let indices: Vec<usize> = match kept_opt {
            Some(map) => map.get(&lp.layer).ok_or_else(|| Error::Internal(format!("missing kept blk.{}", lp.layer)))?.clone(),
            None => (0..lp.e_old).collect(),
        };
        let m = indices.len();
        let router_w = Array::from_slice(&read_control_f32(&mut files, plan, lp, &indices, ExtentTensorKind::RouterWeight, lp.d_model, false)?, &[m, lp.d_model], dev)?;
        let router_b = Array::from_slice(&read_control_f32(&mut files, plan, lp, &indices, ExtentTensorKind::RouterBias, 1, true)?, &[m], dev)?;
        let down_exps_scale = if lp.has_down_scale {
            Some(Array::from_slice(&read_control_f32(&mut files, plan, lp, &indices, ExtentTensorKind::DownExpsScale, 1, false)?, &[m], dev)?)
        } else {
            None
        };
        let exp_probs_b = if lp.has_exp_probs_b {
            Some(Array::from_slice(&read_control_f32(&mut files, plan, lp, &indices, ExtentTensorKind::ExpProbsBias, 1, false)?, &[m], dev)?)
        } else {
            None
        };
        let (mut gate_opt, mut up_opt, mut down_opt) = (None, None, None);
        for &(kind, _, ty, k_in, n_out) in &lp.expert_roles {
            match kind {
                ExtentTensorKind::GateExps => gate_opt = Some(read_experts_bf16(&mut files, plan, lp, &indices, kind, ty, k_in, n_out, dev)?),
                ExtentTensorKind::UpExps => up_opt = Some(read_experts_bf16(&mut files, plan, lp, &indices, kind, ty, k_in, n_out, dev)?),
                ExtentTensorKind::GateUpExps => {
                    let (g, u) = read_fused_gate_up_bf16(&mut files, plan, lp, &indices, ty, k_in, n_out, dev)?;
                    gate_opt = Some(g);
                    up_opt = Some(u);
                }
                ExtentTensorKind::DownExps => down_opt = Some(read_experts_bf16(&mut files, plan, lp, &indices, kind, ty, k_in, n_out, dev)?),
                _ => {}
            }
        }
        let up = up_opt.ok_or_else(|| Error::Format(format!("missing up_exps at blk.{}", lp.layer)))?;
        let gate = match gate_opt {
            Some(g) => g,
            None => Array::scalar(0.0, dev)?.try_astype(Dtype::BF16)?.try_broadcast_to(up.shape())?,
        };
        let down = down_opt.ok_or_else(|| Error::Format(format!("missing down_exps at blk.{}", lp.layer)))?;
        let mut ev: Vec<&Array> = vec![&router_w, &router_b, &gate, &up, &down];
        if let Some(ref sc) = down_exps_scale { ev.push(sc); }
        if let Some(ref epb) = exp_probs_b { ev.push(epb); }
        crate::eval(&ev)?;
        out.insert(lp.layer as usize, OpenLayerParams {
            layer: lp.layer as usize,
            delta_e: m,
            router_w: router_w.try_copy()?,
            router_b: router_b.try_copy()?,
            down_exps_scale: down_exps_scale.map(|a| a.try_copy()).transpose()?,
            exp_probs_b: exp_probs_b.map(|a| a.try_copy()).transpose()?,
            gate: gate.try_copy()?,
            up: up.try_copy()?,
            down: down.try_copy()?,
        });
    }
    Ok(out)
}

type TokenSeqPair = (Vec<Vec<u32>>, Vec<Vec<u32>>);

fn encode_calib_seqs(
    tokenizer: &Tokenizer,
    anchor_probes: &[String],
    calib_texts: &[String],
) -> Result<TokenSeqPair> {
    let enc = |s: &str| -> Result<Vec<u32>> {
        let mut t = tokenizer.encode(s, true)?;
        if t.len() < 2 { t.resize(2, 0); }
        Ok(t)
    };
    let anchor_toks: Vec<Vec<u32>> = anchor_probes.iter().map(|s| enc(s)).collect::<Result<_>>()?;
    let mut calib_toks = anchor_toks.clone();
    for text in calib_texts {
        if !text.trim().is_empty() {
            calib_toks.push(enc(text)?);
        }
    }
    Ok((anchor_toks, calib_toks))
}

/// Collect T2 `ExecMode::Exact` activations and T0 host `f64` REAP scores over candidate extent
/// experts `[E_core .. E_core + E_old)` across anchor probes and optional calibration texts.
pub(super) fn collect_extent_reap_scores(
    model: &LlamaModel,
    tokenizer: &Tokenizer,
    plan: &CompactPlan,
    anchor_probes: &[String],
    calib_texts: &[String],
) -> Result<BTreeMap<u32, CompactLayerStats>> {
    let (dev, act_dt) = (model.device, model.activation_dtype());
    let full_overlay = load_overlay_from_plan(plan, None, dev)?;
    let target_usize: Vec<usize> = plan.layers.iter().map(|lp| lp.layer as usize).collect();
    let (_, calib_toks) = encode_calib_seqs(tokenizer, anchor_probes, calib_texts)?;

    let mut stats: BTreeMap<u32, CompactLayerStats> = plan
        .layers
        .iter()
        .map(|lp| (lp.layer, CompactLayerStats::new_zeroed(lp.e_old)))
        .collect();
    let mut scales_host: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for (&l, op) in &full_overlay {
        if let Some(ref sc) = op.down_exps_scale {
            crate::eval(&[sc])?;
            scales_host.insert(l, sc.to_vec()?);
        }
    }

    for toks in &calib_toks {
        let (_h, caps, taps) = forward_with_extent_overlay(model, toks, None, &full_overlay, &target_usize, true)?;
        for (cap, tap) in caps.iter().zip(&taps) {
            if cap.layer != tap.layer {
                return Err(Error::Internal(format!("extent compact: tap layer mismatch ({} vs {})", cap.layer, tap.layer)));
            }
            let op = full_overlay.get(&cap.layer).ok_or_else(|| Error::Internal(format!("missing overlay blk.{}", cap.layer)))?;
            crate::eval(&[&cap.idx, &cap.weights_f32, &tap.act_in])?;
            let idx_bits = cap.idx.to_bits()?;
            let local_idx: Vec<u32> = idx_bits
                .iter()
                .map(|&id| if (id as usize) >= cap.e_core { (id as usize - cap.e_core) as u32 } else { 0 })
                .collect();
            let local_arr = Array::from_indices(&local_idx, cap.idx.shape(), dev)?;
            let act_in = if tap.act_in.dtype() != op.down.dtype() && tap.act_in.dtype() != Dtype::F32 {
                tap.act_in.try_astype(op.down.dtype())?
            } else {
                tap.act_in.clone()
            };
            let y_ext = Experts::Dense { w: op.down.clone() }
                .forward_with(&act_in, &local_arr, MatmulImpl::Exact)?
                .try_astype(Dtype::F32)?;
            let w_dt = if act_dt == Dtype::F32 {
                cap.weights_f32.clone()
            } else {
                cap.weights_f32.try_astype(act_dt)?.try_astype(Dtype::F32)?
            };
            crate::eval(&[&y_ext, &w_dt])?;
            let (y_vec, w_vec) = (y_ext.to_vec()?, w_dt.to_vec()?);
            let st = stats.get_mut(&(cap.layer as u32)).ok_or_else(|| Error::Internal(format!("missing stats blk.{}", cap.layer)))?;
            accumulate_extent_reap_step_t0(
                st,
                cap.layer as u32,
                cap.e_core,
                cap.idx.shape()[0],
                cap.top_k,
                y_ext.shape()[2],
                &idx_bits,
                &w_vec,
                &y_vec,
                scales_host.get(&cap.layer).map(Vec::as_slice),
            )?;
        }
    }
    Ok(stats)
}

fn ggml_type_to_encodable_format(ty: GgmlType) -> Option<GgufFormat> {
    match ty {
        GgmlType::Q8_0 => Some(GgufFormat::Q8_0),
        GgmlType::Q4_0 => Some(GgufFormat::Q4_0),
        GgmlType::Q4_1 => Some(GgufFormat::Q4_1),
        GgmlType::Q5_0 => Some(GgufFormat::Q5_0),
        GgmlType::Q5_1 => Some(GgufFormat::Q5_1),
        GgmlType::Q2_K => Some(GgufFormat::Q2K),
        GgmlType::Q3_K => Some(GgufFormat::Q3K),
        GgmlType::Q4_K => Some(GgufFormat::Q4K),
        GgmlType::Q5_K => Some(GgufFormat::Q5K),
        GgmlType::Q6_K => Some(GgufFormat::Q6K),
        GgmlType::IQ4_NL => Some(GgufFormat::IQ4NL),
        GgmlType::IQ4_XS => Some(GgufFormat::IQ4XS),
        GgmlType::MXFP4 => Some(GgufFormat::MXFP4),
        GgmlType::Q1_0 => Some(GgufFormat::Q1_0),
        GgmlType::Q2_0 => Some(GgufFormat::Q2_0),
        GgmlType::PTQ1_0 => Some(GgufFormat::PTQ1_0),
        _ => None,
    }
}

fn core_gguf_role_types(path: &Path) -> Result<BTreeMap<(u32, &'static str), GgmlType>> {
    let mut map = BTreeMap::new();
    let meta = std::fs::metadata(path).map_err(|e| Error::Io(format!("extent compact core {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Ok(map);
    }
    let mut f = open_nofollow_regular(path)?;
    let (hdr, _) = gguf::parse_header_from_open_file(&mut f, path)?;
    for t in &hdr.tensors {
        let Some(rest) = t.name.strip_prefix("blk.") else { continue };
        let Some((l_str, suffix)) = rest.split_once('.') else { continue };
        let Ok(layer) = l_str.parse::<u32>() else { continue };
        match suffix {
            "ffn_gate_exps.weight" => { map.insert((layer, "gate"), t.ty); }
            "ffn_up_exps.weight" => { map.insert((layer, "up"), t.ty); }
            "ffn_gate_up_exps.weight" => {
                map.insert((layer, "gate"), t.ty);
                map.insert((layer, "up"), t.ty);
                map.insert((layer, "gate_up"), t.ty);
            }
            "ffn_down_exps.weight" => { map.insert((layer, "down"), t.ty); }
            _ => {}
        }
    }
    Ok(map)
}

fn f32_payload(name: String, dims: Vec<usize>, arr: &Array) -> Result<ExtentTensorPayload> {
    let vals = arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
    let bytes = vals.into_iter().flat_map(f32::to_le_bytes).collect();
    Ok(ExtentTensorPayload { name, ty: GgmlType::F32, dims, bytes })
}

#[allow(clippy::too_many_arguments)]
fn encode_healed_expert(
    arr: &Array,
    delta_e: usize,
    n_out: usize,
    k_in: usize,
    ty: GgmlType,
    role_label: &str,
    im: Option<&LocalImatrixStats>,
    layer_u32: u32,
    warned: &mut BTreeSet<(u32, usize)>,
    warnings: &mut Vec<String>,
) -> Result<Vec<u8>> {
    if ty == GgmlType::NVFP4 {
        return Err(Error::Unsupported(
            "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
        ));
    }
    match ty {
        GgmlType::BF16 => Ok(arr.try_astype(Dtype::BF16)?.try_contiguous()?.to_bits()?.into_iter().flat_map(|w| (w as u16).to_le_bytes()).collect()),
        GgmlType::F16 => Ok(arr.try_astype(Dtype::F16)?.try_contiguous()?.to_bits()?.into_iter().flat_map(|w| (w as u16).to_le_bytes()).collect()),
        GgmlType::F32 => Ok(arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?.into_iter().flat_map(f32::to_le_bytes).collect()),
        other => {
            let Some(fmt) = ggml_type_to_encodable_format(other) else {
                return Err(Error::Unsupported(format!(
                    "extent: REFUSED: seal --quant auto cannot encode {} at blk.{layer_u32}.{role_label}; pass --quant",
                    other.name()
                )));
            };
            if !k_in.is_multiple_of(other.block_size()) {
                return Err(Error::Format(format!(
                    "extent: REFUSED: seal --quant auto cannot encode {} at blk.{layer_u32}.{role_label}; pass --quant",
                    other.name()
                )));
            }
            let vals = arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
            let mut out = Vec::new();
            let use_w = seal_type_uses_imatrix(other);
            for e in 0..delta_e {
                let mut col_w: Option<Vec<f32>> = None;
                if use_w && let Some(st) = im {
                    let cnt = st.counts[e];
                    if cnt == 0 {
                        if warned.insert((layer_u32, e)) {
                            warnings.push(format!("extent seal: warning: blk.{layer_u32} expert {e} 0 hits; unit imatrix 1.0"));
                        }
                        col_w = Some(vec![1.0_f32; k_in]);
                    } else {
                        let (base, inv) = (e * k_in, 1.0_f32 / (cnt as f32));
                        col_w = Some(st.in_sum2[base..base + k_in].iter().map(|&s| {
                            let m = s * inv;
                            if m.is_finite() && m > 0.0 { m } else { 1.0_f32 }
                        }).collect());
                    }
                }
                for r in 0..n_out {
                    let row0 = (e * n_out + r) * k_in;
                    out.extend_from_slice(&quantize(fmt, &vals[row0..row0 + k_in], col_w.as_deref()).map_err(Error::Format)?);
                }
            }
            Ok(out)
        }
    }
}

/// `--heal`: dequantize kept `M_L` experts (`dequant_f32 -> BF16`), short anchor-distillation
/// heal vs frozen `{e_1..e_N}`, local `imatrix`, seal encoding, T0 Core-drift guard check (exit
/// `30` rollback leaving `output_path` untouched on breach), and atomic `ReplacingFile` output.
#[allow(clippy::too_many_arguments)]
pub(super) fn heal_and_seal_compacted(
    model: &mut LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    plan: &CompactPlan,
    kept_per_layer: &BTreeMap<u32, Vec<usize>>,
    scores: &BTreeMap<u32, CompactLayerStats>,
    anchor_probes: &[String],
    output_path: &Path,
    opts: &ExtentCompactOptions,
) -> Result<CompactOutcome> {
    let dev = model.device;
    let target_usize: Vec<usize> = plan.layers.iter().map(|lp| lp.layer as usize).collect();
    let full_frozen = load_overlay_from_plan(plan, None, dev)?;
    let mut healed = load_overlay_from_plan(plan, Some(kept_per_layer), dev)?;
    let (anchor_toks, calib_toks) = encode_calib_seqs(tokenizer, anchor_probes, &opts.calib_texts)?;
    let use_kl65 = model.config.vocab_size >= RMTC_K_TOP;

    let (mut teacher_h, mut teacher_recs) = (Vec::with_capacity(calib_toks.len()), Vec::with_capacity(calib_toks.len()));
    for toks in &calib_toks {
        let inp = &toks[..toks.len() - 1];
        let (ht, _, _) = forward_with_extent_overlay(model, inp, None, &full_frozen, &target_usize, false)?;
        let hn = model.norm_hidden_for_logits(&ht)?;
        if use_kl65 {
            let logits = model.head_post().apply(&model.try_head_linear()?.forward(&hn)?)?.try_astype(Dtype::F32)?;
            crate::eval(&[&hn, &logits])?;
            let vocab_u32 = u32::try_from(model.config.vocab_size)
                .map_err(|_| Error::InvalidArgument("extent compact: vocab_size exceeds u32::MAX".into()))?;
            teacher_recs.push(Some(build_rmtc_records_from_logits(&logits, vocab_u32)?));
        } else {
            crate::eval(&[&hn])?;
            teacher_recs.push(None);
        }
        teacher_h.push(hn);
    }

    let empty_ov = BTreeMap::new();
    let mut anchor_h: Vec<Array> = Vec::with_capacity(anchor_toks.len());
    let mut anchor_routes: Vec<Vec<(Array, Array)>> = Vec::with_capacity(anchor_toks.len());
    for ptoks in &anchor_toks {
        let (ha, caps, _) = forward_with_extent_overlay(model, ptoks, None, &empty_ov, &target_usize, false)?;
        let hn = model.norm_hidden_for_logits(&ha)?;
        let mut to_ev: Vec<&Array> = vec![&hn];
        for c in &caps { to_ev.push(&c.idx); to_ev.push(&c.weights_f32); }
        crate::eval(&to_ev)?;
        anchor_h.push(hn);
        anchor_routes.push(caps.into_iter().map(|c| (c.idx, c.weights_f32)).collect());
    }

    let (mut masters, mut leaves, leaf_dtypes, wd_mults) = flatten_trainable_masters_and_leaves(&healed)?;
    let mut opt = AdamW::new(&masters, opts.lr, opts.weight_decay)?.with_wd_mults(wd_mults)?;
    model.set_moe_exclude_extent_prefetch(true);
    let heal_res: Result<()> = (|| {
        for _ep in 0..opts.epochs {
            for (si, toks) in calib_toks.iter().enumerate() {
                let inp = &toks[..toks.len() - 1];
                let template = healed.clone();
                let lfm2_cell = std::cell::RefCell::new(Vec::<(usize, usize, usize, Array)>::new());
                let (recs_opt, th) = (teacher_recs[si].as_deref(), &teacher_h[si]);
                let (loss_val, grads) = crate::grad::value_and_grad(
                    |p| {
                        let ov = rebuild_overlay_from_leaves(&template, p)?;
                        let (hs, caps, _) = forward_with_extent_overlay(model, inp, None, &ov, &target_usize, false)?;
                        let l_mse = lego_anchor_match_loss(&model.norm_hidden_for_logits(&hs)?, th)?;
                        let l_dist = match recs_opt {
                            Some(recs) => kl65_loss_chunked(model, &hs, recs)?.try_binary(&l_mse, BinaryOp::Add)?,
                            None => l_mse,
                        };
                        let pi = si % anchor_toks.len();
                        let (hp, pcaps, _) =
                            forward_with_extent_overlay(model, &anchor_toks[pi], None, &ov, &target_usize, false)?;
                        let l_match = lego_anchor_match_loss(&model.norm_hidden_for_logits(&hp)?, &anchor_h[pi])?;
                        let mut r_sum: Option<Array> = None;
                        let mut r_n = 0usize;
                        for (ci, cap) in pcaps.iter().enumerate() {
                            let (ref ia, ref wa) = anchor_routes[pi][ci];
                            let lr = lego_anchor_router_js_loss(&cap.idx, &cap.weights_f32, ia, wa, cap.raw_logits_f32.shape()[1])?;
                            r_sum = Some(match r_sum { None => lr, Some(prev) => prev.try_binary(&lr, BinaryOp::Add)? });
                            r_n += 1;
                        }
                        let l_router = match r_sum {
                            Some(s) => s.try_binary(&Array::scalar(r_n.max(1) as f32, dev)?, BinaryOp::Div)?,
                            None => Array::scalar(0.0, dev)?,
                        };
                        let t1 = l_dist.try_binary(&Array::scalar(opts.lambda_feat, dev)?.try_binary(&l_match, BinaryOp::Mul)?, BinaryOp::Add)?;
                        let total = t1.try_binary(&Array::scalar(opts.lambda_router, dev)?.try_binary(&l_router, BinaryOp::Mul)?, BinaryOp::Add)?;
                        *lfm2_cell.borrow_mut() = caps.into_iter().map(|c| (c.layer, c.e_core, c.top_k, c.idx)).collect();
                        Ok(total)
                    },
                    &leaves,
                )?;
                let grads_f32: Vec<Array> = grads.into_iter().map(|g| if g.dtype() == Dtype::F32 { Ok(g) } else { g.try_astype(Dtype::F32) }).collect::<Result<_>>()?;
                let new_masters = opt.step(&masters, &grads_f32)?;
                let new_leaves: Vec<Array> = new_masters.iter().zip(&leaf_dtypes).map(|(m, &dt)| if dt == Dtype::F32 { Ok(m.clone()) } else { m.try_astype(dt) }).collect::<Result<_>>()?;
                let lfm2_caps = lfm2_cell.into_inner();
                let mut ev: Vec<&Array> = vec![&loss_val];
                ev.extend(new_masters.iter());
                ev.extend(new_leaves.iter());
                for (_, _, _, idx) in &lfm2_caps { ev.push(idx); }
                crate::eval(&ev)?;
                if !loss_val.to_vec()?.first().copied().unwrap_or(f32::NAN).is_finite() {
                    return Err(Error::InvalidArgument("extent compact: non-finite heal loss".into()));
                }
                masters = new_masters;
                leaves = new_leaves;
                healed = rebuild_overlay_from_leaves(&healed, &leaves)?;
                for (layer, e_core, top_k, idx_arr) in lfm2_caps {
                    if let Some(op) = healed.get_mut(&layer) && let Some(ref epb) = op.exp_probs_b {
                        let next = update_lfm2_exp_probs_b_host(&epb.to_vec()?, &idx_arr.to_bits()?, e_core, top_k, inp.len())?;
                        op.exp_probs_b = Some(Array::from_slice(&next, &[op.delta_e], dev)?);
                    }
                }
            }
        }
        Ok(())
    })();
    model.set_moe_exclude_extent_prefetch(false);
    heal_res?;

    let imatrix_stats = if opts.use_imatrix { Some(collect_local_staging_imatrix(model, &healed, &calib_toks)?) } else { None };
    let core_role_types = core_gguf_role_types(core_model_path)?;
    let (mut payloads, mut post_quant_overlay, mut warned_zero, mut warnings) = (Vec::new(), BTreeMap::new(), BTreeSet::new(), Vec::new());

    for lp in &plan.layers {
        let l = lp.layer as usize;
        let op = healed.get(&l).ok_or_else(|| Error::Internal(format!("missing healed blk.{l}")))?;
        let (m, d, inter) = (op.delta_e, op.router_w.shape()[1], op.up.shape()[1]);
        payloads.push(f32_payload(ExtentTensorKind::RouterWeight.tensor_name(lp.layer), vec![d, m], &op.router_w)?);
        payloads.push(f32_payload(ExtentTensorKind::RouterBias.tensor_name(lp.layer), vec![m], &op.router_b)?);
        if let Some(ref sc) = op.down_exps_scale { payloads.push(f32_payload(ExtentTensorKind::DownExpsScale.tensor_name(lp.layer), vec![m], sc)?); }
        if let Some(ref epb) = op.exp_probs_b { payloads.push(f32_payload(ExtentTensorKind::ExpProbsBias.tensor_name(lp.layer), vec![m], epb)?); }

        let (mut pq_gate, mut pq_up, mut pq_down) = (op.gate.clone(), op.up.clone(), op.down.clone());
        for &(kind, role_label, orig_ty, k_in, n_out) in &lp.expert_roles {
            let target_ty = match opts.quant {
                SealQuantPolicy::Auto => core_role_types.get(&(lp.layer, role_label)).copied().unwrap_or(orig_ty),
                SealQuantPolicy::Fixed(ty) => ty,
            };
            let (arr_owned, im_role) = match kind {
                ExtentTensorKind::GateExps => (op.gate.clone(), "gate_up"),
                ExtentTensorKind::UpExps => (op.up.clone(), "gate_up"),
                ExtentTensorKind::DownExps => (op.down.clone(), "down"),
                ExtentTensorKind::GateUpExps => (Array::try_concatenate(&[&op.gate, &op.up], 1)?, "gate_up"),
                _ => continue,
            };
            let bytes = encode_healed_expert(&arr_owned, m, n_out, k_in, target_ty, role_label, imatrix_stats.as_ref().and_then(|s| s.get(&(l, im_role))), lp.layer, &mut warned_zero, &mut warnings)?;
            let deq = dequant_raw_to_bf16(&bytes, target_ty, &[m, n_out, k_in], dev)?;
            match kind {
                ExtentTensorKind::GateExps => pq_gate = deq,
                ExtentTensorKind::UpExps => pq_up = deq,
                ExtentTensorKind::DownExps => pq_down = deq,
                ExtentTensorKind::GateUpExps => { pq_gate = deq.try_slice(1, 0, inter)?; pq_up = deq.try_slice(1, inter, 2 * inter)?; }
                _ => {}
            }
            payloads.push(ExtentTensorPayload { name: kind.tensor_name(lp.layer), ty: target_ty, dims: vec![k_in, n_out, m], bytes });
        }
        crate::eval(&[&pq_gate, &pq_up, &pq_down])?;
        post_quant_overlay.insert(l, OpenLayerParams {
            layer: l, delta_e: m, router_w: op.router_w.clone(), router_b: op.router_b.clone(),
            down_exps_scale: op.down_exps_scale.clone(), exp_probs_b: op.exp_probs_b.clone(),
            gate: pq_gate, up: pq_up, down: pq_down,
        });
    }

    let (guard_res, breached) = match evaluate_core_drift_t0(model, &post_quant_overlay, &target_usize, &anchor_toks, &opts.drift) {
        Ok(rep) => { let b = rep.breached_guards.clone(); (rep, b) }
        Err(e) => {
            let b = vec![format!("guard_err:{e}")];
            (CoreDriftReport { kl: f64::NAN, ppl_rel: f64::NAN, router_tv: f64::NAN, router_jaccard: f64::NAN, router_js: f64::NAN, breached_guards: b.clone() }, b)
        }
    };
    let experts_before: usize = plan.layers.iter().map(|lp| lp.e_old).sum();
    let experts_after: usize = plan.layers.iter().map(|lp| lp.keep_m).sum();

    if !breached.is_empty() {
        let rb_msg = format!("extent: ROLLED BACK compact (exit 30): breached [{}]", breached.join(", "));
        return Ok(CompactOutcome {
            receipt: CompactReceipt {
                status: "rolled_back".into(), exit_code: EXIT_ROLLED_BACK, extent_id: opts.extent_id.clone(),
                output: output_path.display().to_string(), inputs_count: plan.inputs.len(),
                experts_before, experts_after, guard_kl: Some(guard_res.kl), guard_router_tv: Some(guard_res.router_tv),
                rolled_back: true, breached_guards: breached,
            },
            output_sha256: None, warnings, rollback_stderr: Some(rb_msg),
            kept_per_layer: kept_per_layer.clone(), scores_per_layer: scores.clone(),
        });
    }

    let meta = build_compacted_metadata(plan, opts, opts.quant.label(), opts.use_imatrix);
    let sha = write_compacted_extent_gguf(output_path, &meta, &payloads, &plan.canonical_inputs)?;
    Ok(CompactOutcome {
        receipt: CompactReceipt {
            status: "ok".into(), exit_code: EXIT_OK, extent_id: opts.extent_id.clone(),
            output: output_path.display().to_string(), inputs_count: plan.inputs.len(),
            experts_before, experts_after, guard_kl: Some(guard_res.kl), guard_router_tv: Some(guard_res.router_tv),
            rolled_back: false, breached_guards: Vec::new(),
        },
        output_sha256: Some(sha), warnings, rollback_stderr: None,
        kept_per_layer: kept_per_layer.clone(), scores_per_layer: scores.clone(),
    })
}
