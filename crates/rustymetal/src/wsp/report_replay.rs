//! Bit-exact `edits.json` (`schema_version: 2`) replay with scoped detach and patched safetensors
//! tensor collection for [`super::WeightEditSession`].

use super::ops::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, resolve_column_target, resolve_target_slice,
};
use super::report::{MoeTensorLayout, ParsedReplayOp, parse_edits_json_v2};
use super::session::WeightEditSession;
use crate::finetune::{PatchSource, PatchTensor};
use crate::glm5::model::Glm5Mixer;
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, Dtype, Error, Result};
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

fn moe_down_candidates(prefix: &str, layer: usize, expert: usize) -> ([String; 7], [String; 4]) {
    let lp = format!("{prefix}layers.{layer}");
    let whole = [
        format!("{lp}.mlp.experts.down_proj"),
        format!("{lp}.mlp.experts.down_proj.weight"),
        format!("{lp}.mlp.experts.w2_weight"),
        format!("{lp}.mlp.switch_mlp.down_proj.weight"),
        format!("{lp}.block_sparse_moe.switch_mlp.down_proj.weight"),
        format!("{lp}.experts.down_proj"),
        format!("{lp}.experts.down_proj.weight"),
    ];
    let slice = [
        format!("{lp}.mlp.experts.{expert}.down_proj.weight"),
        format!("{lp}.block_sparse_moe.experts.{expert}.down_proj.weight"),
        format!("{lp}.block_sparse_moe.experts.{expert}.w2.weight"),
        format!("{lp}.experts.{expert}.down_proj.weight"),
    ];
    (whole, slice)
}

fn check_op_target_in_model(
    model: &LlamaModel,
    src_names: Option<&HashSet<String>>,
    idx: usize,
    entry: &ParsedReplayOp,
) -> Result<()> {
    let not_found = || {
        Error::InvalidArgument(format!(
            "edits.json ops[{idx}]: target {} not found in model",
            entry.target_label
        ))
    };
    let is_lfm2 = crate::nn::probes_nh::nh_is_lfm2(model);
    if let (Some(names), Some(st_name)) = (src_names, entry.safetensors_tensor_name.as_deref()) {
        let st_ok = if names.contains(st_name) {
            true
        } else {
            match &entry.op {
                EditOp::ProjectColumns { layer, target: ColumnTarget::AttnOut, .. }
                | EditOp::ScaleColumns { layer, target: ColumnTarget::AttnOut, .. }
                | EditOp::AddRank1 { layer, target: ColumnTarget::AttnOut, .. }
                | EditOp::AddLowRank { layer, target: ColumnTarget::AttnOut, .. }
                | EditOp::ScaleAttentionHead { layer, .. } => {
                    let phys = if is_lfm2 { *layer / 2 } else { *layer };
                    let lp = format!("{}layers.{phys}", model.decoder_prefix);
                    let lp_log = format!("{}layers.{layer}", model.decoder_prefix);
                    let cands = [
                        format!("{lp_log}.self_attn.o_proj.weight"),
                        format!("{lp}.self_attn.o_proj.weight"),
                        format!("{lp}.mixer.o_proj.weight"),
                        format!("backbone.layers.{phys}.mixer.o_proj.weight"),
                    ];
                    cands.iter().any(|c| c == st_name) && cands.iter().any(|c| names.contains(c))
                }
                EditOp::ProjectColumns { layer, target: ColumnTarget::DenseMlp, .. }
                | EditOp::ScaleColumns { layer, target: ColumnTarget::DenseMlp, .. }
                | EditOp::AddRank1 { layer, target: ColumnTarget::DenseMlp, .. }
                | EditOp::AddLowRank { layer, target: ColumnTarget::DenseMlp, .. } => {
                    let phys = if is_lfm2 { *layer / 2 } else { *layer };
                    let lp = format!("{}layers.{phys}", model.decoder_prefix);
                    let lp_log = format!("{}layers.{layer}", model.decoder_prefix);
                    let cands = [
                        format!("{lp_log}.mlp.down_proj.weight"),
                        format!("{lp}.mlp.down_proj.weight"),
                        format!("{lp}.mixer.down_proj.weight"),
                        format!("{lp}.feed_forward.w2.weight"),
                        format!("backbone.layers.{phys}.mixer.down_proj.weight"),
                    ];
                    cands.iter().any(|c| c == st_name) && cands.iter().any(|c| names.contains(c))
                }
                EditOp::ProjectColumns { layer, target: ColumnTarget::SharedExpert, .. }
                | EditOp::ScaleColumns { layer, target: ColumnTarget::SharedExpert, .. }
                | EditOp::AddRank1 { layer, target: ColumnTarget::SharedExpert, .. }
                | EditOp::AddLowRank { layer, target: ColumnTarget::SharedExpert, .. } => {
                    let phys = if is_lfm2 { *layer / 2 } else { *layer };
                    let lp = format!("{}layers.{phys}", model.decoder_prefix);
                    let lp_log = format!("{}layers.{layer}", model.decoder_prefix);
                    let cands = [
                        format!("{lp_log}.mlp.shared_expert.down_proj.weight"),
                        format!("{lp_log}.mlp.shared_experts.down_proj.weight"),
                        format!("{lp}.mlp.shared_expert.down_proj.weight"),
                        format!("{lp}.mlp.shared_experts.down_proj.weight"),
                        format!("{lp}.mixer.shared_experts.down_proj.weight"),
                        format!("backbone.layers.{phys}.mixer.shared_experts.down_proj.weight"),
                    ];
                    cands.iter().any(|c| c == st_name) && cands.iter().any(|c| names.contains(c))
                }
                EditOp::ProjectColumns { layer, target: ColumnTarget::LinearAttnOut, .. }
                | EditOp::ScaleColumns { layer, target: ColumnTarget::LinearAttnOut, .. }
                | EditOp::AddRank1 { layer, target: ColumnTarget::LinearAttnOut, .. }
                | EditOp::AddLowRank { layer, target: ColumnTarget::LinearAttnOut, .. } => {
                    let phys = if is_lfm2 { *layer / 2 } else { *layer };
                    let lp = format!("{}layers.{phys}", model.decoder_prefix);
                    let lp_log = format!("{}layers.{layer}", model.decoder_prefix);
                    let cands = [
                        format!("{lp_log}.linear_attn.out_proj.weight"),
                        format!("{lp}.linear_attn.out_proj.weight"),
                        format!("{lp}.linear_attn.o_proj.weight"),
                        format!("{lp}.kda.o_proj.weight"),
                        format!("{lp}.self_attn.o_proj.weight"),
                        format!("{lp}.kda_out.weight"),
                        format!("{lp}.mixer.out_proj.weight"),
                        format!("{lp}.mamba.out_proj.weight"),
                        format!("{lp}.shortconv.out_proj.weight"),
                        format!("{lp}.conv.out_proj.weight"),
                        format!("backbone.layers.{phys}.mixer.out_proj.weight"),
                    ];
                    cands.iter().any(|c| c == st_name) && cands.iter().any(|c| names.contains(c))
                }
                EditOp::ProjectExpertColumns { layer, target: ExpertTarget::MoeDown, expert, .. }
                | EditOp::ScaleExpertColumns { layer, target: ExpertTarget::MoeDown, expert, .. }
                | EditOp::AddExpertLowRank { layer, target: ExpertTarget::MoeDown, expert, .. } => {
                    let phys = if is_lfm2 { *layer / 2 } else { *layer };
                    let (w, s) = moe_down_candidates(&model.decoder_prefix, phys, *expert);
                    let (wl, sl) = moe_down_candidates(&model.decoder_prefix, *layer, *expert);
                    wl.iter().chain(sl.iter()).chain(w.iter()).chain(s.iter()).any(|c| c == st_name)
                        && w.iter().chain(s.iter()).any(|c| names.contains(c))
                }
                EditOp::ProjectExpertColumns { layer, target: ExpertTarget::Gemma4MoeDown, .. }
                | EditOp::ScaleExpertColumns { layer, target: ExpertTarget::Gemma4MoeDown, .. }
                | EditOp::AddExpertLowRank { layer, target: ExpertTarget::Gemma4MoeDown, .. } => {
                    let lp = format!("{}layers.{layer}", model.decoder_prefix);
                    let (a, b) = (
                        format!("{lp}.experts.down_proj"),
                        format!("{lp}.experts.down_proj.weight"),
                    );
                    (st_name == a || st_name == b) && (names.contains(&a) || names.contains(&b))
                }
                EditOp::DampPleRows { .. } => true,
                _ => false,
            }
        };
        if !st_ok {
            return Err(Error::InvalidArgument(format!(
                "edits.json ops[{idx}]: target {st_name} not found in model"
            )));
        }
    }
    match &entry.op {
        EditOp::ProjectColumns { layer, target, .. }
        | EditOp::ScaleColumns { layer, target, .. }
        | EditOp::AddRank1 { layer, target, .. }
        | EditOp::AddLowRank { layer, target, .. } => {
            if let Err(e) = resolve_column_target(model, *layer, *target) {
                if matches!(target, ColumnTarget::LinearAttnOut)
                    && matches!(&e, Error::Unsupported(_))
                    && matches!(
                        model.layers.get(*layer).map(|b| &b.mixer),
                        Some(Mixer::Linear(gdn)) if gdn.out_tiled.is_some()
                    )
                {
                    return Err(e);
                }
                return Err(not_found());
            }
        }
        EditOp::ScaleAttentionHead { layer, .. } => {
            if let Some(ink) = &model.inkling2 {
                if *layer >= ink.layers.len() {
                    return Err(not_found());
                }
            } else if let Some(ds) = &model.deepseek2 {
                if *layer >= ds.layers.len() {
                    return Err(not_found());
                }
            } else if let Some(g5) = &model.glm5 {
                let Some(blk) = g5.layers.get(*layer) else {
                    return Err(not_found());
                };
                if !matches!(blk.mixer, Glm5Mixer::Dsa(_)) {
                    return Err(not_found());
                }
            } else if model.nemotron_h.is_some() {
                if !crate::nn::probes_nh::nh_is_attention_layer(model, *layer) {
                    return Err(not_found());
                }
            } else {
                let Some(blk) = model.layers.get(*layer) else {
                    return Err(not_found());
                };
                if !matches!(blk.mixer, Mixer::Attention(_)) {
                    return Err(not_found());
                }
            }
        }
        EditOp::ProjectExpertColumns { layer, target, .. }
        | EditOp::ScaleExpertColumns { layer, target, .. }
        | EditOp::AddExpertLowRank { layer, target, .. } => match target {
            ExpertTarget::MoeDown => {
                if let Some(ink) = &model.inkling2 {
                    if *layer >= ink.layers.len() {
                        return Err(not_found());
                    }
                } else if let Some(res) = crate::nn::probes_nh::resolve_nh_expert_target(model, *layer, 0) {
                    match res {
                        Ok(_) => {}
                        Err(e @ Error::Unsupported(_)) => return Err(e),
                        Err(_) => return Err(not_found()),
                    }
                } else {
                    let Some(ffn) = super::detach::wsp_layer_ffn(model, *layer) else {
                        return Err(not_found());
                    };
                    if !matches!(ffn, FeedForward::Moe(_)) {
                        return Err(not_found());
                    }
                }
            }
            ExpertTarget::Gemma4MoeDown => {
                let ok = model
                    .gemma4
                    .as_ref()
                    .and_then(|g4| g4.layers.get(*layer))
                    .is_some_and(|gl| gl.moe.is_some());
                if !ok {
                    return Err(not_found());
                }
            }
        },
        EditOp::ScaleExpertScalar { layer, .. }
        | EditOp::ScaleExpertScalarsBatch { layer, .. } => {
            let ok = model
                .gemma4
                .as_ref()
                .and_then(|g4| g4.layers.get(*layer))
                .and_then(|gl| gl.moe.as_ref())
                .is_some_and(|m| m.down_exps_scale.is_some());
            if !ok {
                return Err(not_found());
            }
        }
        EditOp::DampPleRows { table_id, .. } => {
            let _ = super::low_rank::resolve_ple_table(model, *table_id)?;
        }
    }
    Ok(())
}

pub(crate) fn prevalidate_and_detach_ops(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    parsed_ops: &[ParsedReplayOp],
) -> Result<()> {
    let src_names = match src_dir {
        Some(d) => Some(crate::finetune::export::read_patched_source_tensor_names(d)?),
        None => None,
    };
    for (idx, entry) in parsed_ops.iter().enumerate() {
        check_op_target_in_model(model, src_names.as_ref(), idx, entry)?;
    }
    super::mutate::check_wsp_supported(model)?;
    let mut touched_layers: BTreeSet<usize> = BTreeSet::new();
    let mut need_attn = false;
    let mut need_moe = false;
    for entry in parsed_ops {
        match &entry.op {
            EditOp::ProjectColumns { layer, target, .. }
            | EditOp::ScaleColumns { layer, target, .. }
            | EditOp::AddRank1 { layer, target, .. }
            | EditOp::AddLowRank { layer, target, .. } => {
                touched_layers.insert(*layer);
                match target {
                    ColumnTarget::AttnOut | ColumnTarget::LinearAttnOut => need_attn = true,
                    ColumnTarget::DenseMlp | ColumnTarget::SharedExpert => need_moe = true,
                }
            }
            EditOp::ScaleAttentionHead { layer, .. } => {
                touched_layers.insert(*layer);
                need_attn = true;
            }
            EditOp::ProjectExpertColumns { layer, .. }
            | EditOp::ScaleExpertColumns { layer, .. }
            | EditOp::ScaleExpertScalar { layer, .. }
            | EditOp::ScaleExpertScalarsBatch { layer, .. }
            | EditOp::AddExpertLowRank { layer, .. } => {
                touched_layers.insert(*layer);
                need_moe = true;
            }
            EditOp::DampPleRows { .. } => {}
        }
    }
    if !touched_layers.is_empty() {
        let layers_vec: Vec<usize> = touched_layers.into_iter().collect();
        let _ = super::mutate::detach_mapped_float_wsp_targets_for(
            model,
            Some(&layers_vec),
            need_attn,
            need_moe,
        )?;
    }
    Ok(())
}

pub(crate) fn replay_parsed_ops(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    parsed_ops: &[ParsedReplayOp],
    collinearity_floor: Option<f64>,
    allow_routed_experts: bool,
    routed_only: bool,
) -> Result<WeightEditSession> {
    for entry in parsed_ops {
        super::ops::check_safe_edit_op(&entry.op, allow_routed_experts)?;
        if routed_only {
            WeightEditSession::check_routed_only_op(&entry.op)?;
        }
    }
    prevalidate_and_detach_ops(model, src_dir, parsed_ops)?;
    let floor = collinearity_floor.unwrap_or(super::session::DEFAULT_COLLINEARITY_FLOOR);
    let mut session = WeightEditSession::with_collinearity_floor(model, floor)?;
    if allow_routed_experts {
        session.set_allow_routed_experts(true);
    }
    session.set_routed_experts_only(routed_only);
    session.snapshot();
    for entry in parsed_ops {
        if let Err(e) = session.apply(model, &entry.op) {
            return match session.rollback(model) {
                Ok(_) => Err(e),
                Err(rb_err) => {
                    model.wsp_mutated = true;
                    model.wsp_patch_digest = None;
                    model.wsp_edit_epoch = model.wsp_edit_epoch.wrapping_add(1);
                    Err(Error::Internal(format!(
                        "WSP replay failed ({e}); rollback also failed ({rb_err}); model weights may be partially mutated"
                    )))
                }
            };
        }
    }
    let _ = session.commit();
    Ok(session)
}

/// Replay ordered `ops[]` from an `edits.json` (`schema_version: 2`) onto `model` using a fresh
/// [`WeightEditSession`], pre-validating all targets upfront, enforcing default safe-target policy
/// (`allow_routed_experts = false`), performing unconditional scoped detach on touched layers, and
/// rolling back atomically on error.
pub fn replay_edits_json(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    edits_json_text: &str,
) -> Result<WeightEditSession> {
    let parsed_ops = parse_edits_json_v2(edits_json_text)?;
    replay_parsed_ops(model, src_dir, &parsed_ops, None, false, false)
}

impl WeightEditSession {
    /// Like [`replay_edits_json`], with explicit opt-in for routed MoE expert targets
    /// (`MoeDown` / `Gemma4MoeDown`) when `allow_routed_experts` is `true`.
    pub fn replay_edits_json_with_routed_experts(
        model: &mut LlamaModel,
        src_dir: Option<&Path>,
        edits_json_text: &str,
        allow_routed_experts: bool,
    ) -> Result<Self> {
        let parsed_ops = parse_edits_json_v2(edits_json_text)?;
        replay_parsed_ops(model, src_dir, &parsed_ops, None, allow_routed_experts, false)
    }
}

/// Collect deduplicated [`PatchTensor`]s for all applied edits in `session` against `model` and
/// `src_dir` (resolving 3-D fused `Whole` vs 2-D per-expert `Slice` MoE layouts and narrowing
/// Gemma 4 `F32` `down_exps_scale` back to on-disk `BF16`/`F16` `router.per_expert_scale` from
/// `src_dir` headers without calling `Weights::open_dir`).
///
/// Fails closed with [`Error::Unsupported`] if `session` contains any host-only
/// [`TargetKey::PleTable`] overlay (which cannot be exported into safetensors).
pub fn collect_patched_tensors(
    model: &LlamaModel,
    src_dir: &Path,
    session: &WeightEditSession,
) -> Result<Vec<PatchTensor>> {
    for edit in session.applied_edits() {
        if let TargetKey::PleTable(id) = edit.target {
            return Err(Error::Unsupported(format!(
                "collect_patched_tensors: host-only PleTable({id}) cannot be exported into safetensors"
            )));
        }
    }
    let src_names = crate::finetune::export::read_patched_source_tensor_names(src_dir)?;
    let p = &model.decoder_prefix;
    let is_inkling2 = session.is_inkling2();
    let is_lfm2 = session.is_lfm2();
    let mut seen_names = HashSet::new();
    let mut patches = Vec::new();

    for edit in session.applied_edits() {
        let key = edit.target;
        let (w, expert_base, rows, in_f) = resolve_target_slice(model, key)?;
        let phys = if is_lfm2 { key.layer() / 2 } else { key.layer() };
        let lp = format!("{p}layers.{phys}");
        let (name, source) = match key {
            TargetKey::AttnOut(_) => {
                let chosen = if is_inkling2 {
                    key.hf_tensor_name_for(p, session.moe_layout, true)
                } else {
                    let cands = [
                        format!("{lp}.self_attn.o_proj.weight"),
                        format!("{lp}.mixer.o_proj.weight"),
                        format!("backbone.layers.{phys}.mixer.o_proj.weight"),
                    ];
                    cands
                        .iter()
                        .find(|c| src_names.contains(*c))
                        .cloned()
                        .unwrap_or_else(|| key.hf_tensor_name_for(p, session.moe_layout, false))
                };
                (chosen, PatchSource::Whole(w.clone()))
            }
            TargetKey::DenseMlp(_) => {
                let cands = [
                    format!("{lp}.mlp.down_proj.weight"),
                    format!("{lp}.mixer.down_proj.weight"),
                    format!("{lp}.feed_forward.w2.weight"),
                    format!("backbone.layers.{phys}.mixer.down_proj.weight"),
                ];
                let chosen = cands
                    .iter()
                    .find(|c| src_names.contains(*c))
                    .cloned()
                    .unwrap_or_else(|| key.hf_tensor_name_for(p, session.moe_layout, is_inkling2));
                (chosen, PatchSource::Whole(w.clone()))
            }
            TargetKey::LinearAttnOut(_) => {
                let cands = [
                    format!("{lp}.linear_attn.out_proj.weight"),
                    format!("{lp}.linear_attn.o_proj.weight"),
                    format!("{lp}.kda.o_proj.weight"),
                    format!("{lp}.self_attn.o_proj.weight"),
                    format!("{lp}.kda_out.weight"),
                    format!("{lp}.mixer.out_proj.weight"),
                    format!("{lp}.mamba.out_proj.weight"),
                    format!("{lp}.shortconv.out_proj.weight"),
                    format!("{lp}.conv.out_proj.weight"),
                    format!("backbone.layers.{phys}.mixer.out_proj.weight"),
                ];
                let chosen = cands
                    .iter()
                    .find(|c| src_names.contains(*c))
                    .cloned()
                    .unwrap_or_else(|| key.hf_tensor_name_for(p, session.moe_layout, is_inkling2));
                (chosen, PatchSource::Whole(w.clone()))
            }
            TargetKey::SharedExpert(l) => {
                let sing = format!("{lp}.mlp.shared_expert.down_proj.weight");
                let plur = format!("{lp}.mlp.shared_experts.down_proj.weight");
                let mix_sh = format!("{lp}.mixer.shared_experts.down_proj.weight");
                let bb_sh = format!("backbone.layers.{phys}.mixer.shared_experts.down_proj.weight");
                let chosen = if src_names.contains(&sing) {
                    sing
                } else if src_names.contains(&plur) {
                    plur
                } else if src_names.contains(&mix_sh) {
                    mix_sh
                } else if src_names.contains(&bb_sh) {
                    bb_sh
                } else if session.shared_expert_plural_layers.contains(&l) {
                    plur
                } else {
                    sing
                };
                (chosen, PatchSource::Whole(w.clone()))
            }
            TargetKey::Gemma4DownExpsScale(_) => {
                let name = key.hf_tensor_name_for(p, session.moe_layout, is_inkling2);
                if !seen_names.insert(name.clone()) {
                    continue;
                }
                let src_dt =
                    crate::finetune::export::read_patched_source_tensor_dtype(src_dir, &name)?;
                let source = match (w.dtype(), src_dt.as_deref()) {
                    (Dtype::F32, Some("BF16")) => {
                        let bits: Vec<u16> = w
                            .to_vec()?
                            .into_iter()
                            .map(reference::fp::f32_to_bf16)
                            .collect();
                        PatchSource::Whole(Array::from_bits16(
                            &bits,
                            w.shape(),
                            Dtype::BF16,
                            w.device(),
                        )?)
                    }
                    (Dtype::F32, Some("F16")) => {
                        let bits: Vec<u16> = w
                            .to_vec()?
                            .into_iter()
                            .map(reference::fp::f32_to_f16)
                            .collect();
                        PatchSource::Whole(Array::from_bits16(
                            &bits,
                            w.shape(),
                            Dtype::F16,
                            w.device(),
                        )?)
                    }
                    _ => PatchSource::Whole(w.clone()),
                };
                patches.push(PatchTensor { name, source });
                continue;
            }
            TargetKey::Gemma4MoeDown(_, _) => {
                let primary = format!("{lp}.experts.down_proj");
                let alt = format!("{lp}.experts.down_proj.weight");
                let chosen = if src_names.contains(&primary) || !src_names.contains(&alt) {
                    primary
                } else {
                    alt
                };
                (chosen, PatchSource::Whole(w.clone()))
            }
            TargetKey::MoeDown(_, e) => {
                let (whole_cands, slice_cands) = moe_down_candidates(p, phys, e);
                if let Some(found) = whole_cands.iter().find(|c| src_names.contains(*c)) {
                    (found.clone(), PatchSource::Whole(w.clone()))
                } else if let Some(found) = slice_cands.iter().find(|c| src_names.contains(*c)) {
                    (
                        found.clone(),
                        PatchSource::Slice {
                            array: w.clone(),
                            elem_offset: expert_base,
                            len: rows * in_f,
                        },
                    )
                } else {
                    let fallback = key.hf_tensor_name_for(p, session.moe_layout, is_inkling2);
                    let src = match session.moe_layout {
                        MoeTensorLayout::FusedV5 => PatchSource::Whole(w.clone()),
                        MoeTensorLayout::PerExpert => PatchSource::Slice {
                            array: w.clone(),
                            elem_offset: expert_base,
                            len: rows * in_f,
                        },
                    };
                    (fallback, src)
                }
            }
            TargetKey::PleTable(id) => {
                return Err(Error::Unsupported(format!(
                    "collect_patched_tensors: host-only PleTable({id}) cannot be exported into safetensors"
                )));
            }
        };
        if seen_names.insert(name.clone()) {
            patches.push(PatchTensor { name, source });
        }
    }
    Ok(patches)
}
