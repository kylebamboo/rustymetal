//! Staged weight/projection/norm patch planning and atomic commit helpers for `LoraAdapter::merge_into`.

use crate::finetune::{PatchSource, PatchTensor};
use crate::lora::io::peft_prefix;
use crate::lora::saved::SavedKind;
use crate::lora::{LoraAdapter, LoraLayer, Module, PEFT_PREFIX, dora, ia3};
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::collections::HashSet;

pub(super) fn merge_weight(w: &Array, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<Option<Array>> {
    let dt_out = target_dt.unwrap_or(w.dtype());
    if let Some(l) = lora {
        if let Some(ia3_st) = &l.ia3 {
            return Ok(Some(ia3::merge_ia3_weight(w, ia3_st, dt_out)?));
        }
        if let Some(dora) = &l.dora {
            return Ok(Some(dora::merge_dora_weight(w, &l.a, &l.b, l.scale, &dora.m, dt_out)?));
        }
        let ba = l.b.try_matmul(&l.folded_a(&l.a)?)?;
        let delta = ba.try_binary(&Array::scalar(l.scale, w.device())?, BinaryOp::Mul)?;
        let w32 = w.try_astype(Dtype::F32)?.try_binary(&delta, BinaryOp::Add)?;
        Ok(Some(w32.try_astype(dt_out)?.try_contiguous()?))
    } else if w.dtype() != dt_out {
        Ok(Some(w.try_astype(dt_out)?.try_contiguous()?))
    } else {
        Ok(None)
    }
}

pub(super) struct LinPatch {
    pub(super) w: Option<Array>,
    pub(super) bias: Option<Array>,
}

impl LinPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.w {
            out.push(w);
        }
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }

    pub(super) fn apply(self, dst: &mut Linear) -> Result<()> {
        let Linear::Dense { w, bias } = dst else {
            return Err(Error::Internal("LinPatch applied to non-dense Linear".into()));
        };
        if let Some(nw) = self.w {
            *w = nw;
        }
        if let Some(nb) = self.bias
            && let Some(b) = bias
        {
            *b = nb;
        }
        Ok(())
    }
}

pub(super) fn plan_linear(l: &Linear, lora: Option<&LoraLayer>, target_dt: Option<Dtype>) -> Result<LinPatch> {
    let Linear::Dense { w, bias } = l else {
        return Err(Error::Internal("plan_linear called on non-dense Linear".into()));
    };
    let nw = merge_weight(w, lora, target_dt)?;
    let nb = match (bias, lora.and_then(|lo| lo.ia3.as_ref()), target_dt) {
        (Some(b), Some(ia3_st), _) => ia3::merge_ia3_bias(b, ia3_st, target_dt.unwrap_or(b.dtype()))?,
        (Some(b), None, Some(dt)) if b.dtype() != dt => Some(b.try_astype(dt)?.try_contiguous()?),
        _ => None,
    };
    Ok(LinPatch { w: nw, bias: nb })
}

pub(super) enum ProjPatch {
    Fused(LinPatch),
    Separate(Vec<LinPatch>),
}

impl ProjPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            ProjPatch::Fused(p) => p.collect(out),
            ProjPatch::Separate(ps) => ps.iter().for_each(|p| p.collect(out)),
        }
    }

    pub(super) fn apply(self, dst: &mut Projections) -> Result<()> {
        match (self, dst) {
            (ProjPatch::Fused(p), Projections::Fused { layer, .. }) => p.apply(layer),
            (ProjPatch::Separate(ps), Projections::Separate(ls)) => {
                for (p, l) in ps.into_iter().zip(ls) {
                    p.apply(l)?;
                }
                Ok(())
            }
            _ => Err(Error::Internal("ProjPatch variant mismatch".into())),
        }
    }
}

pub(super) fn plan_projections(p: &Projections, loras: &[Option<&LoraLayer>], target_dt: Option<Dtype>) -> Result<ProjPatch> {
    match p {
        Projections::Separate(ls) => {
            // Gemma 4 global layers with `attention_k_eq_v` have no `v_proj`, so `Separate` holds
            // [Q, K] while callers pass [Q, K, V=None]; accept a trailing all-None tail.
            let loras = if loras.len() > ls.len() && loras[ls.len()..].iter().all(Option::is_none) {
                &loras[..ls.len()]
            } else {
                loras
            };
            if ls.len() != loras.len() {
                return Err(Error::Internal("projection count != lora count".into()));
            }
            Ok(ProjPatch::Separate(ls.iter().zip(loras).map(|(l, lo)| plan_linear(l, *lo, target_dt)).collect::<Result<_>>()?))
        }
        Projections::Grouped { .. } => Err(Error::Unsupported("lora-merge does not support grouped mixed-quant projections".into())),
        Projections::Fused { layer, sizes } => {
            let loras = if loras.len() > sizes.len() && loras[sizes.len()..].iter().all(Option::is_none) {
                &loras[..sizes.len()]
            } else {
                loras
            };
            if sizes.len() != loras.len() {
                return Err(Error::Internal("fused sizes count != lora count".into()));
            }
            let Linear::Dense { w, bias } = layer else {
                return Err(Error::Internal("plan_projections fused non-dense".into()));
            };
            let nw = if loras.iter().all(Option::is_none) && target_dt.is_none_or(|dt| w.dtype() == dt) {
                None
            } else {
                let mut parts = Vec::with_capacity(sizes.len());
                let mut start = 0usize;
                for (&sz, lo) in sizes.iter().zip(loras) {
                    let sl = w.try_slice(0, start, start + sz)?;
                    parts.push(merge_weight(&sl, *lo, target_dt)?.unwrap_or(sl));
                    start += sz;
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
            };
            let nb = match bias {
                None => None,
                Some(b) => {
                    let dt_b = target_dt.unwrap_or(b.dtype());
                    let any_ia3_out = loras.iter().flatten().any(|lo| lo.ia3.as_ref().is_some_and(|s| !s.is_feedforward));
                    if any_ia3_out {
                        let mut b_parts = Vec::with_capacity(sizes.len());
                        let mut b_off = 0usize;
                        for (&sz, lo) in sizes.iter().zip(loras) {
                            let b_sl = b.try_slice(0, b_off, b_off + sz)?;
                            let upd = match lo.and_then(|l| l.ia3.as_ref()) {
                                Some(ia3_st) => ia3::merge_ia3_bias(&b_sl, ia3_st, dt_b)?.unwrap_or(b_sl),
                                None if b_sl.dtype() != dt_b => b_sl.try_astype(dt_b)?.try_contiguous()?,
                                None => b_sl,
                            };
                            b_parts.push(upd);
                            b_off += sz;
                        }
                        let refs: Vec<&Array> = b_parts.iter().collect();
                        Some(Array::try_concatenate(&refs, 0)?.try_contiguous()?)
                    } else if b.dtype() != dt_b {
                        Some(b.try_astype(dt_b)?.try_contiguous()?)
                    } else {
                        None
                    }
                }
            };
            Ok(ProjPatch::Fused(LinPatch { w: nw, bias: nb }))
        }
    }
}

pub(super) struct NormPatch {
    pub(super) weight: Option<Array>,
    pub(super) zc_raw: Option<Array>,
}

impl NormPatch {
    pub(super) fn collect<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(w) = &self.weight {
            out.push(w);
        }
        if let Some(r) = &self.zc_raw {
            out.push(r);
        }
    }

    pub(super) fn apply(self, dst: &mut RmsNorm) {
        if let Some(r) = self.zc_raw {
            dst.zc_raw = Some(r);
        }
        if let Some(w) = self.weight {
            dst.weight = w;
        }
    }
}

pub(super) fn plan_norm(n: &RmsNorm, target_dt: Option<Dtype>) -> Result<NormPatch> {
    let Some(dt) = target_dt else {
        return Ok(NormPatch { weight: None, zc_raw: None });
    };
    match &n.zc_raw {
        Some(raw) if raw.dtype() != dt => {
            let nr = raw.try_astype(dt)?.try_contiguous()?;
            let nw = nr.try_astype(Dtype::F32)?.try_binary(&Array::scalar(1.0, nr.device())?, BinaryOp::Add)?.try_contiguous()?;
            Ok(NormPatch { weight: Some(nw), zc_raw: Some(nr) })
        }
        Some(_) => Ok(NormPatch { weight: None, zc_raw: None }),
        None if n.weight.dtype() != dt => Ok(NormPatch { weight: Some(n.weight.try_astype(dt)?.try_contiguous()?), zc_raw: None }),
        None => Ok(NormPatch { weight: None, zc_raw: None }),
    }
}

pub(super) enum MixerPatch {
    Attention {
        qkv: ProjPatch,
        o: LinPatch,
        q_norm: Option<NormPatch>,
        k_norm: Option<NormPatch>,
    },
    Linear {
        proj: ProjPatch,
        out: LinPatch,
        conv_w: Option<(Array, Vec<Array>)>,
        dt_bias: Option<(Array, Array)>,
        ones: Option<Array>,
    },
}

pub(super) enum FfnPatch {
    Dense {
        gate_up: ProjPatch,
        down: LinPatch,
    },
    Moe {
        router: LinPatch,
        gate: Option<Array>,
        up: Option<Array>,
        down: Option<Array>,
        shared_gu: Option<ProjPatch>,
        shared_down: Option<LinPatch>,
        shared_gate: Option<LinPatch>,
    },
}

pub(super) struct BlockPatch {
    pub(super) input_norm: NormPatch,
    pub(super) post_attn_norm: NormPatch,
    pub(super) mixer: MixerPatch,
    pub(super) ffn: FfnPatch,
}

/// True when every dense decoder slot that `merge_into(..., Some(dt))` would cast already has `dt`.
pub(super) fn all_merge_slots_have_dtype(model: &LlamaModel, dt: Dtype) -> bool {
    let lin_ok = |l: &Linear| match l {
        Linear::Dense { w, bias } => {
            w.dtype() == dt && bias.as_ref().is_none_or(|b| b.dtype() == dt)
        }
        _ => false,
    };
    let proj_ok = |p: &Projections| match p {
        Projections::Fused { layer, .. } => lin_ok(layer),
        Projections::Separate(ls) => ls.iter().all(lin_ok),
        Projections::Grouped { .. } => false,
    };
    let norm_ok = |n: &RmsNorm| match &n.zc_raw {
        Some(raw) => raw.dtype() == dt,
        None => n.weight.dtype() == dt,
    };
    if model.embed.resident_linear().is_none_or(|embed| !lin_ok(embed)) || !norm_ok(&model.norm) {
        return false;
    }
    if model.lm_head.as_ref().is_some_and(|h| !lin_ok(h)) {
        return false;
    }
    for b in &model.layers {
        if !norm_ok(&b.input_norm) || !norm_ok(&b.post_attn_norm) {
            return false;
        }
        let mixer_ok = match &b.mixer {
            Mixer::Attention(a) => {
                proj_ok(&a.qkv)
                    && lin_ok(&a.o)
                    && a.q_norm.as_ref().is_none_or(norm_ok)
                    && a.k_norm.as_ref().is_none_or(norm_ok)
            }
            Mixer::Linear(la) => {
                proj_ok(&la.proj)
                    && lin_ok(&la.out)
                    && la.conv_w.dtype() == dt
                    && la.dt_bias_raw.dtype() == dt
            }
        };
        if !mixer_ok {
            return false;
        }
        let ffn_ok = match &b.mlp {
            FeedForward::Dense(m) => proj_ok(&m.gate_up) && lin_ok(&m.down),
            FeedForward::Moe(m) => {
                lin_ok(&m.router)
                    && [&m.gate, &m.up, &m.down]
                        .iter()
                        .all(|ex| matches!(ex, Experts::Dense { w } if w.dtype() == dt))
                    && m.shared.as_ref().is_none_or(|sh| {
                        proj_ok(&sh.mlp.gate_up)
                            && lin_ok(&sh.mlp.down)
                            && sh.gate.as_ref().is_none_or(lin_ok)
                    })
            }
        };
        if !ffn_ok {
            return false;
        }
    }
    true
}

/// Plan modified [`PatchTensor`]s for a same-dtype [`LoraAdapter::merge_into`] against `src_names`
/// (valid both before and after `merge_into` because same-dtype merge preserves every slot's dtype
/// and shape).
///
/// Returns `Ok(None)` when `model.gemma4.is_none()` and an adapted MoE layer uses an on-disk
/// layout without 1:1 patched writeback (e.g. fused-v5 `experts.gate_up_proj` when `Gate` or `Up`
/// is adapted), signalling `save_merged_checkpoint_with_opts` to fall back to
/// `save_checkpoint_merged`.
pub(super) fn plan_merged_patches(
    model: &LlamaModel,
    adapter: &LoraAdapter,
    src_names: &HashSet<String>,
) -> Result<Option<Vec<PatchTensor>>> {
    let p = &model.decoder_prefix;
    let peft_p = peft_prefix(model);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |name: String, source: PatchSource| {
        if seen.insert(name.clone()) {
            out.push(PatchTensor { name, source });
        }
    };
    let bias_modified = |lo: Option<&LoraLayer>| -> bool {
        lo.and_then(|l| l.ia3.as_ref()).is_some_and(|s| !s.is_feedforward)
    };
    let push_lin = |push: &mut dyn FnMut(String, PatchSource),
                    base_name: &str,
                    lin: &Linear,
                    lo: Option<&LoraLayer>|
     -> Result<()> {
        if lo.is_none() {
            return Ok(());
        }
        let Linear::Dense { w, bias } = lin else {
            return Err(Error::Internal("expected dense Linear for LoRA merge".into()));
        };
        push(format!("{base_name}.weight"), PatchSource::Whole(w.clone()));
        if let Some(b) = bias
            && bias_modified(lo)
        {
            push(format!("{base_name}.bias"), PatchSource::Whole(b.clone()));
        }
        Ok(())
    };
    let push_proj = |push: &mut dyn FnMut(String, PatchSource),
                     lp: &str,
                     proj: &Projections,
                     mods: &[(Module, &str)],
                     fused_sub: Option<&str>,
                     layer_idx: usize|
     -> Result<()> {
        match proj {
            Projections::Separate(parts) => {
                for (lin, &(m, sub)) in parts.iter().zip(mods) {
                    push_lin(push, &format!("{lp}.{sub}"), lin, adapter.get(layer_idx, m))?;
                }
            }
            Projections::Fused { layer, sizes } => {
                let Linear::Dense { w, bias } = layer else {
                    return Err(Error::Internal(
                        "expected dense Fused projection for LoRA merge".into(),
                    ));
                };
                if let Some(fsub) = fused_sub {
                    let fw = format!("{lp}.{fsub}.weight");
                    if src_names.contains(&fw) {
                        if mods.iter().any(|&(m, _)| adapter.get(layer_idx, m).is_some()) {
                            push(fw, PatchSource::Whole(w.clone()));
                            if let Some(b) = bias
                                && mods
                                    .iter()
                                    .any(|&(m, _)| bias_modified(adapter.get(layer_idx, m)))
                            {
                                push(format!("{lp}.{fsub}.bias"), PatchSource::Whole(b.clone()));
                            }
                        }
                        return Ok(());
                    }
                }
                let in_dim = w.shape().get(1).copied().unwrap_or(0);
                let mut start_row = 0usize;
                for (&rows, &(m, sub)) in sizes.iter().zip(mods) {
                    let lo = adapter.get(layer_idx, m);
                    if lo.is_some() {
                        push(
                            format!("{lp}.{sub}.weight"),
                            PatchSource::Slice {
                                array: w.clone(),
                                elem_offset: start_row * in_dim,
                                len: rows * in_dim,
                            },
                        );
                        if let Some(b) = bias
                            && bias_modified(lo)
                        {
                            push(
                                format!("{lp}.{sub}.bias"),
                                PatchSource::Slice {
                                    array: b.clone(),
                                    elem_offset: start_row,
                                    len: rows,
                                },
                            );
                        }
                    }
                    start_row += rows;
                }
            }
            Projections::Grouped { .. } => {
                return Err(Error::Unsupported(
                    "lora-merge does not support grouped mixed-quant projections".into(),
                ));
            }
        }
        Ok(())
    };

    for (i, b) in model.layers.iter().enumerate() {
        let lp = format!("{p}layers.{i}");
        match &b.mixer {
            Mixer::Attention(a) => {
                let n_qkv = match &a.qkv {
                    Projections::Separate(ls) => ls.len(),
                    Projections::Fused { sizes, .. } => sizes.len(),
                    Projections::Grouped { .. } => 0,
                };
                let mods_3 = [
                    (Module::Q, "self_attn.q_proj"),
                    (Module::K, "self_attn.k_proj"),
                    (Module::V, "self_attn.v_proj"),
                ];
                let mods = &mods_3[..n_qkv.min(mods_3.len())];
                push_proj(&mut push, &lp, &a.qkv, mods, Some("self_attn.qkv_proj"), i)?;
                push_lin(
                    &mut push,
                    &format!("{lp}.self_attn.o_proj"),
                    &a.o,
                    adapter.get(i, Module::O),
                )?;
            }
            Mixer::Linear(la) => {
                let mods = [
                    (Module::InProjQkv, "linear_attn.in_proj_qkv"),
                    (Module::InProjZ, "linear_attn.in_proj_z"),
                    (Module::InProjB, "linear_attn.in_proj_b"),
                    (Module::InProjA, "linear_attn.in_proj_a"),
                ];
                push_proj(&mut push, &lp, &la.proj, &mods, None, i)?;
                push_lin(
                    &mut push,
                    &format!("{lp}.linear_attn.out_proj"),
                    &la.out,
                    adapter.get(i, Module::OutProj),
                )?;
            }
        }
        match &b.mlp {
            FeedForward::Dense(mlp) => {
                let gu_mods = [(Module::Gate, "mlp.gate_proj"), (Module::Up, "mlp.up_proj")];
                push_proj(&mut push, &lp, &mlp.gate_up, &gu_mods, Some("mlp.gate_up_proj"), i)?;
                push_lin(
                    &mut push,
                    &format!("{lp}.mlp.down_proj"),
                    &mlp.down,
                    adapter.get(i, Module::Down),
                )?;
            }
            FeedForward::Moe(moe) => {
                let has_fused_v5_gu = [
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    format!("{lp}.mlp.experts.gate_up_proj.weight"),
                    format!("{lp}.block_sparse_moe.experts.gate_up_proj"),
                    format!("{lp}.block_sparse_moe.experts.gate_up_proj.weight"),
                ]
                .iter()
                .any(|k| src_names.contains(k));
                if has_fused_v5_gu
                    && (adapter.get(i, Module::Gate).is_some()
                        || adapter.get(i, Module::Up).is_some())
                    && model.gemma4.is_none()
                {
                    return Ok(None);
                }
                let has_mlp_sw = ["gate_proj", "up_proj", "down_proj"]
                    .iter()
                    .any(|en| src_names.contains(&format!("{lp}.mlp.switch_mlp.{en}.weight")));
                let has_bsm_sw = ["gate_proj", "up_proj", "down_proj"].iter().any(|en| {
                    src_names.contains(&format!("{lp}.block_sparse_moe.switch_mlp.{en}.weight"))
                });
                let has_bsm_router =
                    src_names.contains(&format!("{lp}.block_sparse_moe.gate.weight"));

                for (m, en, mix_en, ex) in [
                    (Module::Gate, "gate_proj", "w1", &moe.gate),
                    (Module::Up, "up_proj", "w3", &moe.up),
                    (Module::Down, "down_proj", "w2", &moe.down),
                ] {
                    if adapter.get(i, m).is_none() {
                        continue;
                    }
                    let Experts::Dense { w } = ex else {
                        return Err(Error::Internal(
                            "expected dense Experts for LoRA merge".into(),
                        ));
                    };
                    let (num_e, rows, cols) = (w.shape()[0], w.shape()[1], w.shape()[2]);
                    if has_mlp_sw {
                        push(
                            format!("{lp}.mlp.switch_mlp.{en}.weight"),
                            PatchSource::Whole(w.clone()),
                        );
                    } else if has_bsm_sw {
                        push(
                            format!("{lp}.block_sparse_moe.switch_mlp.{en}.weight"),
                            PatchSource::Whole(w.clone()),
                        );
                    } else if m == Module::Down
                        && let Some(found) = [
                            format!("{lp}.mlp.experts.down_proj"),
                            format!("{lp}.mlp.experts.down_proj.weight"),
                            format!("{lp}.block_sparse_moe.experts.down_proj"),
                            format!("{lp}.block_sparse_moe.experts.down_proj.weight"),
                        ]
                        .into_iter()
                        .find(|c| src_names.contains(c))
                    {
                        push(found, PatchSource::Whole(w.clone()));
                    } else if has_bsm_router {
                        if model.gemma4.is_none()
                            && !(0..num_e).all(|e| {
                                src_names.contains(&format!(
                                    "{lp}.block_sparse_moe.experts.{e}.{mix_en}.weight"
                                ))
                            })
                        {
                            return Ok(None);
                        }
                        for e in 0..num_e {
                            push(
                                format!("{lp}.block_sparse_moe.experts.{e}.{mix_en}.weight"),
                                PatchSource::Slice {
                                    array: w.clone(),
                                    elem_offset: e * rows * cols,
                                    len: rows * cols,
                                },
                            );
                        }
                    } else {
                        for e in 0..num_e {
                            push(
                                format!("{lp}.mlp.experts.{e}.{en}.weight"),
                                PatchSource::Slice {
                                    array: w.clone(),
                                    elem_offset: e * rows * cols,
                                    len: rows * cols,
                                },
                            );
                        }
                    }
                }
                if let Some(sh) = &moe.shared {
                    let sgu = [
                        (Module::SharedGate, "mlp.shared_expert.gate_proj"),
                        (Module::SharedUp, "mlp.shared_expert.up_proj"),
                    ];
                    push_proj(
                        &mut push,
                        &lp,
                        &sh.mlp.gate_up,
                        &sgu,
                        Some("mlp.shared_expert.gate_up_proj"),
                        i,
                    )?;
                    push_lin(
                        &mut push,
                        &format!("{lp}.mlp.shared_expert.down_proj"),
                        &sh.mlp.down,
                        adapter.get(i, Module::SharedDown),
                    )?;
                }
            }
        }
    }

    for kind in adapter.saved_kinds() {
        let name = match kind {
            SavedKind::LmHead => format!("{}.weight", model.lm_head_prefix),
            _ => {
                let peft_n = kind.peft_name(&peft_p);
                let tail = peft_n.strip_prefix(PEFT_PREFIX).unwrap_or(&peft_n);
                if p != &peft_p
                    && let Some(rest) = tail.strip_prefix(&peft_p)
                {
                    format!("{p}{rest}")
                } else {
                    tail.to_string()
                }
            }
        };
        let w = match kind {
            SavedKind::InputNorm(i) => {
                let n = &model
                    .layers
                    .get(i)
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?
                    .input_norm;
                n.zc_raw.as_ref().unwrap_or(&n.weight)
            }
            SavedKind::PostAttnNorm(i) => {
                let n = &model
                    .layers
                    .get(i)
                    .ok_or_else(|| Error::InvalidArgument(format!("layer {i} out of range")))?
                    .post_attn_norm;
                n.zc_raw.as_ref().unwrap_or(&n.weight)
            }
            SavedKind::QNorm(i) => {
                let n = model
                    .layers
                    .get(i)
                    .and_then(|b| b.attn())
                    .and_then(|a| a.q_norm.as_ref())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no q_norm")))?;
                n.zc_raw.as_ref().unwrap_or(&n.weight)
            }
            SavedKind::KNorm(i) => {
                let n = model
                    .layers
                    .get(i)
                    .and_then(|b| b.attn())
                    .and_then(|a| a.k_norm.as_ref())
                    .ok_or_else(|| Error::Unsupported(format!("layer {i} has no k_norm")))?;
                n.zc_raw.as_ref().unwrap_or(&n.weight)
            }
            SavedKind::FinalNorm => model.norm.zc_raw.as_ref().unwrap_or(&model.norm.weight),
            SavedKind::LmHead => kind.model_weight(model)?,
        };
        push(name, PatchSource::Whole(w.clone()));
    }
    Ok(Some(out))
}
