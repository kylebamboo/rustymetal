//! Float WSP target discovery, mapped-weight detachment, and logical parameter accounting.

#[path = "detach_spine.rs"]
mod detach_spine;

pub(crate) use detach_spine::{
    has_sigmoid_pre_input_moe, wsp_attn_head_geometry, wsp_layer_ffn, wsp_num_experts_at_layer,
    wsp_num_layers,
};

use crate::glm5::model::Glm5Mixer;
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections};
use crate::{Array, Error, Result};
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

/// Infer MoE tensor layout (`FusedV5` vs `PerExpert`) from `model.w0_identity` (or `source_dir`
/// headers when `w0_identity` is absent) instead of `is_mapped_weight()`, so detached fused 3-D
/// weights are never misclassified as `PerExpert`.
pub(crate) fn infer_session_moe_layout(model: &LlamaModel) -> super::report::MoeTensorLayout {
    if model.inkling2.is_some() || model.gemma4.is_some() {
        return super::report::MoeTensorLayout::FusedV5;
    }
    if let Some(id) = model.w0_identity() {
        return if id.moe_layout == "per_expert" {
            super::report::MoeTensorLayout::PerExpert
        } else {
            super::report::MoeTensorLayout::FusedV5
        };
    }
    if let Some(dir) = model.source_dir.as_deref()
        && let Ok(names) = crate::finetune::export::read_patched_source_tensor_names(dir)
        && names.iter().any(|n| {
            n.contains(".experts.")
                && (n.ends_with(".down_proj.weight") || n.ends_with(".w2.weight"))
                && !n.ends_with(".experts.down_proj.weight")
        })
    {
        return super::report::MoeTensorLayout::PerExpert;
    }
    super::report::MoeTensorLayout::FusedV5
}

/// Infer which physical layers in a safetensors-backed MoE checkpoint use plural
/// `mlp.shared_experts.*` naming instead of singular `mlp.shared_expert.*`.
pub(crate) fn infer_shared_expert_plural_layers(model: &LlamaModel) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    let Some(dir) = model.source_dir.as_deref() else {
        return out;
    };
    let Ok(names) = crate::finetune::export::read_patched_source_tensor_names(dir) else {
        return out;
    };
    let pfx = format!("{}layers.", model.decoder_prefix);
    for name in names {
        if let Some(rest) = name.strip_prefix(&pfx)
            && let Some((layer_str, tail)) = rest.split_once('.')
            && tail.starts_with("mlp.shared_experts.")
            && let Ok(layer) = layer_str.parse::<usize>()
        {
            out.insert(layer);
        }
    }
    out
}

/// Returns `true` iff `model` has at least one dense float (`F32`/`F16`/`BF16`) MoE down-projection
/// target (`Experts::Dense`), inspected strictly per layer.
pub fn has_any_float_moe_target(model: &LlamaModel) -> bool {
    let is_float_exp = |e: &Experts| matches!(e, Experts::Dense { w } if w.dtype().is_float());
    if let Some(ink) = &model.inkling2 {
        return ink.layers.iter().any(|l| is_float_exp(&l.moe.down));
    }
    if let Some(g4) = &model.gemma4
        && g4.layers.iter().any(|gl| gl.moe.as_ref().is_some_and(|m| is_float_exp(&m.down_exps)))
    {
        return true;
    }
    if let Some(ds) = &model.deepseek2 {
        return ds.layers.iter().any(|b| matches!(&b.mlp, FeedForward::Moe(m) if is_float_exp(&m.down)));
    }
    if let Some(g5) = &model.glm5 {
        return g5.layers.iter().any(|b| matches!(&b.mlp, FeedForward::Moe(m) if is_float_exp(&m.down)));
    }
    if let Some(has) = crate::nn::probes_nh::nh_has_any_float_moe_target(model) {
        return has;
    }
    model
        .layers
        .iter()
        .any(|b| matches!(&b.mlp, FeedForward::Moe(m) if is_float_exp(&m.down)))
}

/// Returns `true` iff `model` has at least one `Experts::Offloaded` MoE layer (whose per-layer
/// unpinned offload refusal is emitted by `resolve_expert_target`).
pub(crate) fn has_any_offloaded_moe(model: &LlamaModel) -> bool {
    let off = |f: &FeedForward| matches!(f, FeedForward::Moe(m) if matches!(&m.down, Experts::Offloaded(_)));
    model.layers.iter().any(|b| off(&b.mlp))
        || model.deepseek2.as_ref().is_some_and(|ds| ds.layers.iter().any(|b| off(&b.mlp)))
        || model.glm5.as_ref().is_some_and(|g5| g5.layers.iter().any(|b| off(&b.mlp)))
        || model.gemma4.as_ref().is_some_and(|g4| {
            g4.layers
                .iter()
                .any(|gl| gl.moe.as_ref().is_some_and(|m| matches!(&m.down_exps, Experts::Offloaded(_))))
        })
        || model
            .inkling2
            .as_ref()
            .is_some_and(|ink| ink.layers.iter().any(|l| matches!(&l.moe.down, Experts::Offloaded(_))))
        || crate::nn::probes_nh::nh_has_any_offloaded_moe(model)
}

/// Returns `true` iff `model` has at least one editable float (`F32`/`F16`/`BF16`) WSP target
/// tensor (`Linear::Dense` `o_proj`/`down_proj`/`shared_expert.down_proj`, `Experts::Dense`
/// `moe.down`, or Gemma 4 `down_exps_scale`). Inspected strictly per layer.
pub fn has_any_float_wsp_target(model: &LlamaModel) -> bool {
    let is_float_lin = |l: &Linear| matches!(l, Linear::Dense { w, .. } if w.dtype().is_float());
    let is_float_exp = |e: &Experts| matches!(e, Experts::Dense { w } if w.dtype().is_float());
    let ffn_has_float = |mlp: &FeedForward| match mlp {
        FeedForward::Dense(m) => is_float_lin(&m.down),
        FeedForward::Moe(m) => {
            is_float_exp(&m.down) || m.shared.as_ref().is_some_and(|sh| is_float_lin(&sh.mlp.down))
        }
    };
    if let Some(ink) = &model.inkling2 {
        return ink.layers.iter().any(|l| is_float_lin(&l.o_proj) || is_float_exp(&l.moe.down));
    }
    if let Some(ds) = &model.deepseek2 {
        return ds.layers.iter().any(|b| is_float_lin(&b.o_proj) || ffn_has_float(&b.mlp));
    }
    if let Some(g5) = &model.glm5 {
        return g5.layers.iter().any(|b| {
            let mix_ok = match &b.mixer {
                Glm5Mixer::Dsa(d) => is_float_lin(&d.o_proj),
                Glm5Mixer::Kda(k) => is_float_lin(&k.o_proj),
            };
            mix_ok || ffn_has_float(&b.mlp)
        });
    }
    if let Some(has) = crate::nn::probes_nh::nh_has_any_float_wsp_target(model) {
        return has;
    }
    for blk in &model.layers {
        match &blk.mixer {
            Mixer::Attention(a) if is_float_lin(&a.o) => return true,
            Mixer::Linear(gdn) if gdn.out_tiled.is_none() && is_float_lin(&gdn.out) => return true,
            _ => {}
        }
        if ffn_has_float(&blk.mlp) {
            return true;
        }
    }
    if let Some(g4) = &model.gemma4 {
        for gl in &g4.layers {
            if let Some(moe) = &gl.moe
                && (is_float_exp(&moe.down_exps)
                    || moe.down_exps_scale.as_ref().is_some_and(|s| s.dtype().is_float()))
            {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
enum DetachSlot {
    InkOProj(usize),
    InkMoeDown(usize),
    StdOProj(usize),
    StdLinearOut(usize),
    StdDenseDown(usize),
    StdMoeDown(usize),
    StdSharedDown(usize),
    G4MoeDown(usize),
    G4MoeScale(usize),
    DsOProj(usize),
    DsDenseDown(usize),
    DsMoeDown(usize),
    DsSharedDown(usize),
    Glm5DsaOProj(usize),
    Glm5KdaOProj(usize),
    Glm5DenseDown(usize),
    Glm5MoeDown(usize),
    Glm5SharedDown(usize),
}

/// Detach mapped or shared float WSP target tensors into dedicated `Pooled` buffers (`offset == 0`,
/// `ref_count == 1`, `strong_count == 1`, `!is_mapped_file()`) in one batched `crate::eval`,
/// leaving quantized `Experts::Gguf` and `Experts::Offloaded` zero-copy `mmap`-ed.
///
/// Must be called **before** [`super::WeightEditSession::new`] so `ModelFingerprint` captures
/// the detached `NodeId`s. On error, `model` is left completely untouched.
pub fn detach_mapped_float_wsp_targets(model: &mut LlamaModel) -> Result<usize> {
    detach_mapped_float_wsp_targets_for(model, None, true, true)
}

/// Scoped variant of [`detach_mapped_float_wsp_targets`]: detaches only float WSP targets on
/// layers in `layers` (all layers when `None`) for attention (`attn == true`) and/or MoE/FFN
/// (`moe == true`), leaving untouched layers and targets zero-copy `mmap`-ed.
///
/// Must be called **before** [`super::WeightEditSession::new`] so `ModelFingerprint` captures
/// the detached `NodeId`s. On error, `model` is left completely untouched.
pub fn detach_mapped_float_wsp_targets_for(
    model: &mut LlamaModel,
    layers: Option<&[usize]>,
    attn: bool,
    moe: bool,
) -> Result<usize> {
    if !attn && !moe {
        return Ok(0);
    }
    if model.nemotron_h.is_some() {
        return crate::nn::probes_nh::detach_nh_mapped_float_wsp_targets_for(model, layers, attn, moe);
    }
    let layer_ok = |l: usize| layers.is_none_or(|ls| ls.contains(&l));
    let mut staged: Vec<(DetachSlot, Array)> = Vec::new();
    let mut consider = |slot: DetachSlot, w: &Array| -> Result<()> {
        if !w.dtype().is_float() {
            return Ok(());
        }
        if w.ref_count() != 1 {
            return Err(Error::Unsupported(format!(
                "WSP detach refused: target weight Array is shared externally (ref_count = {}, expected 1)",
                w.ref_count()
            )));
        }
        let needs_detach = w.is_immutable_weight()
            || w.offset() != 0
            || w.storage().is_none_or(|s| Arc::strong_count(&s) > 2);
        if needs_detach {
            staged.push((slot, w.try_copy()?));
        }
        Ok(())
    };

    if let Some(ink) = &model.inkling2 {
        for (ip, layer) in ink.layers.iter().enumerate() {
            if !layer_ok(ip) {
                continue;
            }
            if attn
                && let Linear::Dense { w, .. } = &layer.o_proj
            {
                consider(DetachSlot::InkOProj(ip), w)?;
            }
            if moe
                && let Experts::Dense { w } = &layer.moe.down
            {
                consider(DetachSlot::InkMoeDown(ip), w)?;
            }
        }
    }
    for (i, blk) in model.layers.iter().enumerate() {
        if !layer_ok(i) {
            continue;
        }
        if attn {
            match &blk.mixer {
                Mixer::Attention(a) => {
                    if let Linear::Dense { w, .. } = &a.o {
                        consider(DetachSlot::StdOProj(i), w)?;
                    }
                }
                Mixer::Linear(gdn) => {
                    if gdn.out_tiled.is_none()
                        && let Linear::Dense { w, .. } = &gdn.out
                    {
                        consider(DetachSlot::StdLinearOut(i), w)?;
                    }
                }
            }
        }
        if moe {
            match &blk.mlp {
                FeedForward::Dense(mlp) => {
                    if let Linear::Dense { w, .. } = &mlp.down {
                        consider(DetachSlot::StdDenseDown(i), w)?;
                    }
                }
                FeedForward::Moe(m) => {
                    if let Experts::Dense { w } = &m.down {
                        consider(DetachSlot::StdMoeDown(i), w)?;
                    }
                    if let Some(sh) = &m.shared
                        && let Linear::Dense { w, .. } = &sh.mlp.down
                    {
                        consider(DetachSlot::StdSharedDown(i), w)?;
                    }
                }
            }
        }
    }
    if moe
        && let Some(g4) = &model.gemma4
    {
        for (i, gl) in g4.layers.iter().enumerate() {
            if !layer_ok(i) {
                continue;
            }
            if let Some(m) = &gl.moe {
                if let Experts::Dense { w } = &m.down_exps {
                    consider(DetachSlot::G4MoeDown(i), w)?;
                }
                if let Some(s) = &m.down_exps_scale {
                    consider(DetachSlot::G4MoeScale(i), s)?;
                }
            }
        }
    }

    if let Some(ds) = &model.deepseek2 {
        for (i, blk) in ds.layers.iter().enumerate() {
            if !layer_ok(i) {
                continue;
            }
            if attn && let Linear::Dense { w, .. } = &blk.o_proj {
                consider(DetachSlot::DsOProj(i), w)?;
            }
            if moe {
                match &blk.mlp {
                    FeedForward::Dense(mlp) => {
                        if let Linear::Dense { w, .. } = &mlp.down {
                            consider(DetachSlot::DsDenseDown(i), w)?;
                        }
                    }
                    FeedForward::Moe(m) => {
                        if let Experts::Dense { w } = &m.down {
                            consider(DetachSlot::DsMoeDown(i), w)?;
                        }
                        if let Some(sh) = &m.shared && let Linear::Dense { w, .. } = &sh.mlp.down {
                            consider(DetachSlot::DsSharedDown(i), w)?;
                        }
                    }
                }
            }
        }
    }
    if let Some(g5) = &model.glm5 {
        for (i, blk) in g5.layers.iter().enumerate() {
            if !layer_ok(i) {
                continue;
            }
            if attn {
                match &blk.mixer {
                    Glm5Mixer::Dsa(d) => {
                        if let Linear::Dense { w, .. } = &d.o_proj {
                            consider(DetachSlot::Glm5DsaOProj(i), w)?;
                        }
                    }
                    Glm5Mixer::Kda(k) => {
                        if let Linear::Dense { w, .. } = &k.o_proj {
                            consider(DetachSlot::Glm5KdaOProj(i), w)?;
                        }
                    }
                }
            }
            if moe {
                match &blk.mlp {
                    FeedForward::Dense(mlp) => {
                        if let Linear::Dense { w, .. } = &mlp.down {
                            consider(DetachSlot::Glm5DenseDown(i), w)?;
                        }
                    }
                    FeedForward::Moe(m) => {
                        if let Experts::Dense { w } = &m.down {
                            consider(DetachSlot::Glm5MoeDown(i), w)?;
                        }
                        if let Some(sh) = &m.shared && let Linear::Dense { w, .. } = &sh.mlp.down {
                            consider(DetachSlot::Glm5SharedDown(i), w)?;
                        }
                    }
                }
            }
        }
    }
    if staged.is_empty() {
        return Ok(0);
    }
    let refs: Vec<&Array> = staged.iter().map(|(_, cp)| cp).collect();
    crate::eval(&refs)?;

    let count = staged.len();
    for (slot, cp) in staged {
        match slot {
            DetachSlot::InkOProj(ip) => {
                if let Some(ink) = &mut model.inkling2
                    && let Linear::Dense { w, .. } = &mut ink.layers[ip].o_proj
                {
                    *w = cp;
                }
            }
            DetachSlot::InkMoeDown(ip) => {
                if let Some(ink) = &mut model.inkling2
                    && let Experts::Dense { w } = &mut ink.layers[ip].moe.down
                {
                    *w = cp;
                }
            }
            DetachSlot::StdOProj(i) => {
                if let Mixer::Attention(a) = &mut model.layers[i].mixer
                    && let Linear::Dense { w, .. } = &mut a.o
                {
                    *w = cp;
                }
            }
            DetachSlot::StdLinearOut(i) => {
                if let Mixer::Linear(gdn) = &mut model.layers[i].mixer
                    && let Linear::Dense { w, .. } = &mut gdn.out
                {
                    *w = cp;
                }
            }
            DetachSlot::StdDenseDown(i) => {
                if let FeedForward::Dense(mlp) = &mut model.layers[i].mlp
                    && let Linear::Dense { w, .. } = &mut mlp.down
                {
                    *w = cp;
                }
            }
            DetachSlot::StdMoeDown(i) => {
                if let FeedForward::Moe(moe) = &mut model.layers[i].mlp
                    && let Experts::Dense { w } = &mut moe.down
                {
                    *w = cp;
                }
            }
            DetachSlot::StdSharedDown(i) => {
                if let FeedForward::Moe(moe) = &mut model.layers[i].mlp
                    && let Some(sh) = &mut moe.shared
                    && let Linear::Dense { w, .. } = &mut sh.mlp.down
                {
                    *w = cp;
                }
            }
            DetachSlot::G4MoeDown(i) => {
                if let Some(g4) = &mut model.gemma4
                    && let Some(moe) = &mut g4.layers[i].moe
                    && let Experts::Dense { w } = &mut moe.down_exps
                {
                    *w = cp;
                }
            }
            DetachSlot::G4MoeScale(i) => {
                if let Some(g4) = &mut model.gemma4
                    && let Some(moe) = &mut g4.layers[i].moe
                    && let Some(s) = &mut moe.down_exps_scale
                {
                    *s = cp;
                }
            }
            DetachSlot::DsOProj(i) => {
                if let Some(ds) = &mut model.deepseek2 && let Linear::Dense { w, .. } = &mut ds.layers[i].o_proj {
                    *w = cp;
                }
            }
            DetachSlot::DsDenseDown(i) => {
                if let Some(ds) = &mut model.deepseek2 && let FeedForward::Dense(mlp) = &mut ds.layers[i].mlp && let Linear::Dense { w, .. } = &mut mlp.down {
                    *w = cp;
                }
            }
            DetachSlot::DsMoeDown(i) => {
                if let Some(ds) = &mut model.deepseek2 && let FeedForward::Moe(moe) = &mut ds.layers[i].mlp && let Experts::Dense { w } = &mut moe.down {
                    *w = cp;
                }
            }
            DetachSlot::DsSharedDown(i) => {
                if let Some(ds) = &mut model.deepseek2 && let FeedForward::Moe(moe) = &mut ds.layers[i].mlp && let Some(sh) = &mut moe.shared && let Linear::Dense { w, .. } = &mut sh.mlp.down {
                    *w = cp;
                }
            }
            DetachSlot::Glm5DsaOProj(i) => {
                if let Some(g5) = &mut model.glm5 && let Glm5Mixer::Dsa(d) = &mut g5.layers[i].mixer && let Linear::Dense { w, .. } = &mut d.o_proj {
                    *w = cp;
                }
            }
            DetachSlot::Glm5KdaOProj(i) => {
                if let Some(g5) = &mut model.glm5 && let Glm5Mixer::Kda(k) = &mut g5.layers[i].mixer && let Linear::Dense { w, .. } = &mut k.o_proj {
                    *w = cp;
                }
            }
            DetachSlot::Glm5DenseDown(i) => {
                if let Some(g5) = &mut model.glm5 && let FeedForward::Dense(mlp) = &mut g5.layers[i].mlp && let Linear::Dense { w, .. } = &mut mlp.down {
                    *w = cp;
                }
            }
            DetachSlot::Glm5MoeDown(i) => {
                if let Some(g5) = &mut model.glm5 && let FeedForward::Moe(moe) = &mut g5.layers[i].mlp && let Experts::Dense { w } = &mut moe.down {
                    *w = cp;
                }
            }
            DetachSlot::Glm5SharedDown(i) => {
                if let Some(g5) = &mut model.glm5 && let FeedForward::Moe(moe) = &mut g5.layers[i].mlp && let Some(sh) = &mut moe.shared && let Linear::Dense { w, .. } = &mut sh.mlp.down {
                    *w = cp;
                }
            }
        }
    }
    Ok(count)
}

fn shape_product_u64(shape: &[usize]) -> u64 {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
        .unwrap_or(u64::MAX)
}

fn account_linear_quant(
    lin: &Linear,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    match lin {
        Linear::Dense { .. } => {}
        Linear::Gguf { w, .. } => {
            for a in w.distinct_planes() {
                skip_ids.insert(a.ptr_id() as usize);
            }
            let key = w.logical_ptr_id();
            if key != 0 && seen_logical.insert(key) {
                *logical_quant = logical_quant.saturating_add(shape_product_u64(w.shape()));
            }
        }
        Linear::Quantized { wq, scales, biases, group, .. } => {
            let wq_id = wq.ptr_id() as usize;
            skip_ids.insert(wq_id);
            skip_ids.insert(scales.ptr_id() as usize);
            skip_ids.insert(biases.ptr_id() as usize);
            if seen_logical.insert(wq_id) {
                let out_f = wq.shape().first().copied().unwrap_or(0);
                let in_f = scales.shape().get(1).copied().unwrap_or(0).saturating_mul(*group);
                *logical_quant = logical_quant.saturating_add(shape_product_u64(&[out_f, in_f]));
            }
        }
    }
}

fn account_proj_quant(
    proj: &Projections,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    match proj {
        Projections::Fused { layer, .. } => {
            account_linear_quant(layer, skip_ids, seen_logical, logical_quant);
        }
        Projections::Grouped { groups, .. } => {
            for (l, _) in groups {
                account_linear_quant(l, skip_ids, seen_logical, logical_quant);
            }
        }
        Projections::Separate(parts) => {
            for l in parts {
                account_linear_quant(l, skip_ids, seen_logical, logical_quant);
            }
        }
    }
}

fn account_experts_quant(
    ex: &Experts,
    skip_ids: &mut HashSet<usize>,
    seen_logical: &mut HashSet<usize>,
    logical_quant: &mut u64,
) {
    match ex {
        Experts::Dense { .. } => {}
        Experts::Gguf { w } => {
            for a in w.distinct_planes() {
                skip_ids.insert(a.ptr_id() as usize);
            }
            let key = w.logical_ptr_id();
            if key != 0 && seen_logical.insert(key) {
                *logical_quant = logical_quant.saturating_add(shape_product_u64(w.shape()));
            }
        }
        Experts::Quantized { wq, scales, biases, group, .. } => {
            let wq_id = wq.ptr_id() as usize;
            skip_ids.insert(wq_id);
            skip_ids.insert(scales.ptr_id() as usize);
            skip_ids.insert(biases.ptr_id() as usize);
            if seen_logical.insert(wq_id) {
                let e = wq.shape().first().copied().unwrap_or(0);
                let out_f = wq.shape().get(1).copied().unwrap_or(0);
                let in_f = scales.shape().get(2).copied().unwrap_or(0).saturating_mul(*group);
                *logical_quant =
                    logical_quant.saturating_add(shape_product_u64(&[e, out_f, in_f]));
            }
        }
        Experts::Offloaded(h) => {
            *logical_quant =
                logical_quant.saturating_add(shape_product_u64(&[h.num_experts, h.rows, h.cols]));
        }
        Experts::Split(s) => {
            account_experts_quant(&s.core, skip_ids, seen_logical, logical_quant);
            account_experts_quant(&s.extra, skip_ids, seen_logical, logical_quant);
        }
    }
}

/// Count total logical weight parameters across `model`: deduplicates float tensors by `Node`
/// identity, skips duplicate Inkling 2 `w_kc` transpose caches and packed `Gguf`/`Quantized`
/// planes, and adds logical `shape.iter().product()` for every `Linear::Gguf`/`Quantized` and
/// `Experts::Gguf`/`Quantized`/`Offloaded` weight.
pub(crate) fn count_model_params(model: &LlamaModel) -> u64 {
    let mut skip_ids = HashSet::new();
    let mut seen_logical = HashSet::new();
    let mut logical_quant = 0u64;

    if let Some(embed) = model.embed.resident_linear() {
        account_linear_quant(embed, &mut skip_ids, &mut seen_logical, &mut logical_quant);
    }
    if let Some(lm) = &model.lm_head {
        account_linear_quant(lm, &mut skip_ids, &mut seen_logical, &mut logical_quant);
    }
    for blk in &model.layers {
        match &blk.mixer {
            Mixer::Attention(a) => {
                account_proj_quant(&a.qkv, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_linear_quant(&a.o, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
            Mixer::Linear(gdn) => {
                account_proj_quant(&gdn.proj, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_linear_quant(&gdn.out, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
        }
        detach_spine::account_ffn_quant(&blk.mlp, &mut skip_ids, &mut seen_logical, &mut logical_quant);
    }
    detach_spine::account_mla_kda_quant(model, &mut skip_ids, &mut seen_logical, &mut logical_quant);
    if let Some(g4) = &model.gemma4 {
        for gl in &g4.layers {
            if let Some(moe) = &gl.moe {
                account_linear_quant(&moe.router, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_experts_quant(&moe.gate_exps, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_experts_quant(&moe.up_exps, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_experts_quant(&moe.down_exps, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
        }
    }
    if let Some(ink) = &model.inkling2 {
        for il in &ink.layers {
            if let crate::inkling2::Inkling2AttnKind::Global { k_conv_proj, v_conv_proj, .. } = &il.kind {
                account_linear_quant(k_conv_proj, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_linear_quant(v_conv_proj, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
            account_proj_quant(&il.q_rel_sink_gate, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            for l in [&il.k_proj, &il.v_proj, &il.o_proj, &il.moe.router] {
                account_linear_quant(l, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
            account_experts_quant(&il.moe.gate_up, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            account_experts_quant(&il.moe.down, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            for sc in [&il.k_conv, &il.v_conv, &il.attn_post_conv, &il.ffn_post_conv] {
                skip_ids.insert(sc.w_kc.ptr_id() as usize);
            }
        }
        for ll in &ink.loop_layers {
            for ctrl in &ll.ctrls {
                account_linear_quant(&ctrl.down, &mut skip_ids, &mut seen_logical, &mut logical_quant);
                account_proj_quant(&ctrl.gain_forget, &mut skip_ids, &mut seen_logical, &mut logical_quant);
            }
        }
    }

    let mut seen = HashSet::new();
    let mut total = 0u64;
    for a in crate::lora::base_arrays(model) {
        let id = a.ptr_id() as usize;
        if !skip_ids.contains(&id) && seen.insert(id) {
            total = total.saturating_add(a.size() as u64);
        }
    }
    total.saturating_add(logical_quant)
}

/// Remaining Metal wired headroom (`effective_wired_limit().saturating_sub(max(currentAllocatedSize, live_bytes))`),
/// or `None` when no Metal device or wired ceiling is available.
pub fn metal_wired_headroom_bytes() -> Option<u64> {
    let facts = crate::preflight::probe();
    let limit = facts.effective_wired_limit()?;
    let metal_alloc = kernels::metal::Device::system_default()
        .ok()
        .map_or(0, |d| d.current_allocated_size());
    let live = crate::alloc::live_bytes().max(0) as u64;
    Some(limit.saturating_sub(metal_alloc.max(live)))
}

/// Auto-cap the idle Metal buffer pool at `512 MiB` when wired headroom is `< 20 GiB` (and the
/// current cap exceeds `512 MiB`). Returns the pinned stderr warning when capped, or `None`.
pub fn maybe_cap_wsp_metal_pool(headroom_bytes: Option<u64>, device: crate::Device) -> Option<String> {
    const GIB: u64 = 1 << 30;
    const CAP_512_MIB: usize = 512 << 20;
    const HEADROOM_20_GIB: u64 = 20 << 30;
    if device != crate::Device::Gpu {
        return None;
    }
    let headroom = headroom_bytes?;
    if headroom < HEADROOM_20_GIB && crate::alloc::max_cached_bytes() > CAP_512_MIB {
        crate::alloc::set_max_cached_bytes(CAP_512_MIB);
        let headroom_gib = headroom as f64 / (GIB as f64);
        Some(format!(
            "warning: wsp: capping idle Metal buffer pool at 512 MiB ({headroom_gib:.1} GiB wired headroom); pass --low-mem for 256 MiB"
        ))
    } else {
        None
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::Device;
    use crate::gguf_quant::{GgufFormat, GgufWeight};

    #[test]
    fn account_experts_quant_counts_both_halves_of_split_expert_rows() {
        let (e, im, d) = (4usize, 8usize, 256usize);
        let raw_len = GgufFormat::Q4K.raw_len(e * 2 * im, d).unwrap();
        let fused =
            GgufWeight::from_blocks(&vec![0u8; raw_len], GgufFormat::Q4K, &[e, 2 * im, d], Device::Cpu)
                .unwrap();
        let mut parts = fused.try_split_expert_rows(&[im, im]).unwrap();
        let up = parts.pop().unwrap();
        let gate = parts.pop().unwrap();

        // Both split halves share the underlying qs storage plane, but have distinct logical_ptr_id().
        assert_eq!(gate.distinct_planes()[0].ptr_id(), up.distinct_planes()[0].ptr_id());
        assert_ne!(gate.logical_ptr_id(), up.logical_ptr_id());

        let mut skip_ids = HashSet::new();
        let mut seen_logical = HashSet::new();
        let mut logical_quant = 0u64;
        account_experts_quant(&Experts::Gguf { w: gate }, &mut skip_ids, &mut seen_logical, &mut logical_quant);
        account_experts_quant(&Experts::Gguf { w: up }, &mut skip_ids, &mut seen_logical, &mut logical_quant);

        assert_eq!(
            logical_quant,
            (2 * e * im * d) as u64,
            "both gate and up split expert views must be counted"
        );
        assert!(
            skip_ids.contains(&(fused.distinct_planes()[0].ptr_id() as usize)),
            "shared packed qs plane must stay in skip_ids"
        );
    }
}
