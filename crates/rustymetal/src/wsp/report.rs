//! Deterministic `edits.json` (`schema_version: 2`) serialization, `TargetKey::hf_tensor_name`
//! mapping, bit-exact `ops[]` replay, and patched safetensors tensor collection for
//! [`super::WeightEditSession`].

use super::ops::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, resolve_column_target, resolve_target_slice,
};
use super::session::WeightEditSession;
use crate::finetune::{PatchSource, PatchTensor};
use crate::json::{self, Json};
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, Dtype, Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;

/// On-disk Hugging Face safetensors layout for standard `FeedForward::Moe` (`TargetKey::MoeDown`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeTensorLayout {
    /// Fused 3-D `[E, D, I]` (`{prefix}layers.{l}.mlp.experts.down_proj`, `PatchSource::Whole`).
    FusedV5,
    /// Per-expert 2-D `[D, I]` (`{prefix}layers.{l}.mlp.experts.{e}.down_proj.weight`, `PatchSource::Slice`).
    PerExpert,
}

impl TargetKey {
    /// Canonical Hugging Face safetensors tensor name for this editable target under `prefix`
    /// (`"model.language_model."` or `"model."`).
    pub fn hf_tensor_name(self, prefix: &str, layout: MoeTensorLayout) -> String {
        let l = self.layer();
        let lp = format!("{prefix}layers.{l}");
        match self {
            TargetKey::AttnOut(_) => format!("{lp}.self_attn.o_proj.weight"),
            TargetKey::DenseMlp(_) => format!("{lp}.mlp.down_proj.weight"),
            TargetKey::SharedExpert(_) => format!("{lp}.mlp.shared_expert.down_proj.weight"),
            TargetKey::Gemma4MoeDown(_, _) => format!("{lp}.experts.down_proj"),
            TargetKey::MoeDown(_, e) => match layout {
                MoeTensorLayout::FusedV5 => format!("{lp}.mlp.experts.down_proj"),
                MoeTensorLayout::PerExpert => format!("{lp}.mlp.experts.{e}.down_proj.weight"),
            },
            TargetKey::Gemma4DownExpsScale(_) => format!("{lp}.router.per_expert_scale"),
        }
    }
}

fn json_f64(v: f64) -> Json {
    Json::from_f64(v).unwrap_or(Json::Null)
}

fn bits_array(vals: &[f32]) -> Json {
    Json::Array(vals.iter().map(|&x| Json::from_u64(u64::from(x.to_bits()))).collect())
}

fn serialize_replay_op(
    applied: &super::session::AppliedEdit,
    op: &EditOp,
    prefix: &str,
    layout: MoeTensorLayout,
) -> Json {
    let key = applied.target;
    let mut fields = vec![
        ("op_kind".into(), Json::String(applied.op_kind.into())),
        ("layer".into(), Json::from_u64(key.layer() as u64)),
        ("target_kind".into(), Json::String(key.kind_name().into())),
        (
            "safetensors_tensor_name".into(),
            Json::String(key.hf_tensor_name(prefix, layout)),
        ),
        ("gguf_tensor_name".into(), Json::String(key.gguf_tensor_name())),
        (
            "cols".into(),
            Json::Array(applied.cols.iter().map(|&c| Json::from_u64(c as u64)).collect()),
        ),
    ];
    match op {
        EditOp::ProjectColumns { dir_f32, alpha, norm_preserving, .. } => {
            fields.push(("dir_f32_bits".into(), bits_array(dir_f32)));
            fields.push(("alpha_bits".into(), Json::from_u64(u64::from(alpha.to_bits()))));
            fields.push(("norm_preserving".into(), Json::Bool(*norm_preserving)));
        }
        EditOp::ProjectExpertColumns { expert, dir_f32, alpha, norm_preserving, .. } => {
            fields.push(("expert".into(), Json::from_u64(*expert as u64)));
            fields.push(("dir_f32_bits".into(), bits_array(dir_f32)));
            fields.push(("alpha_bits".into(), Json::from_u64(u64::from(alpha.to_bits()))));
            fields.push(("norm_preserving".into(), Json::Bool(*norm_preserving)));
        }
        EditOp::AddRank1 { u_f32, v_f32, alpha, .. } => {
            fields.push(("u_f32_bits".into(), bits_array(u_f32)));
            fields.push(("v_f32_bits".into(), bits_array(v_f32)));
            fields.push(("alpha_bits".into(), Json::from_u64(u64::from(alpha.to_bits()))));
        }
        EditOp::ScaleColumns { scale, .. } => {
            fields.push(("scale_bits".into(), Json::from_u64(u64::from(scale.to_bits()))));
        }
        EditOp::ScaleExpertColumns { expert, scale, .. } => {
            fields.push(("expert".into(), Json::from_u64(*expert as u64)));
            fields.push(("scale_bits".into(), Json::from_u64(u64::from(scale.to_bits()))));
        }
        EditOp::ScaleAttentionHead { head, scale, .. } => {
            fields.push(("head".into(), Json::from_u64(*head as u64)));
            fields.push(("scale_bits".into(), Json::from_u64(u64::from(scale.to_bits()))));
        }
        EditOp::ScaleExpertScalar { expert, scale, .. } => {
            fields.push(("expert".into(), Json::from_u64(*expert as u64)));
            fields.push(("scale_bits".into(), Json::from_u64(u64::from(scale.to_bits()))));
        }
        EditOp::ScaleExpertScalarsBatch { multipliers, .. } => {
            let mults = multipliers
                .iter()
                .map(|&(e, m)| {
                    Json::Array(vec![
                        Json::from_u64(e as u64),
                        Json::from_u64(u64::from(m.to_bits())),
                    ])
                })
                .collect();
            fields.push(("multipliers".into(), Json::Array(mults)));
        }
    }
    Json::Object(fields)
}

pub(crate) fn edits_json(session: &WeightEditSession) -> String {
    let mut per_layer: BTreeMap<usize, usize> = BTreeMap::new();
    for e in &session.applied {
        *per_layer.entry(e.target.layer()).or_insert(0) += 1;
    }

    let mut per_target_cols: BTreeMap<TargetKey, BTreeSet<usize>> = BTreeMap::new();
    for &(key, col) in session.unique_edited.keys() {
        per_target_cols.entry(key).or_default().insert(col);
    }

    let targets_json: Vec<Json> = per_target_cols
        .into_iter()
        .map(|(key, cols)| {
            let mut fields = vec![
                ("layer".into(), Json::from_u64(key.layer() as u64)),
                ("target_kind".into(), Json::String(key.kind_name().into())),
                ("gguf_tensor_name".into(), Json::String(key.gguf_tensor_name())),
            ];
            if let Some(e) = key.expert() {
                fields.push(("expert".into(), Json::from_u64(e as u64)));
            }
            fields.push((
                "col_indices".into(),
                Json::Array(cols.into_iter().map(|c| Json::from_u64(c as u64)).collect()),
            ));
            Json::Object(fields)
        })
        .collect();

    let applied_json: Vec<Json> = session
        .applied
        .iter()
        .map(|a| {
            let mut fields = vec![
                ("op_kind".into(), Json::String(a.op_kind.into())),
                ("layer".into(), Json::from_u64(a.target.layer() as u64)),
                ("target_kind".into(), Json::String(a.target.kind_name().into())),
                ("gguf_tensor_name".into(), Json::String(a.target.gguf_tensor_name())),
            ];
            if let Some(e) = a.target.expert() {
                fields.push(("expert".into(), Json::from_u64(e as u64)));
            }
            fields.push((
                "cols".into(),
                Json::Array(a.cols.iter().map(|&c| Json::from_u64(c as u64)).collect()),
            ));
            fields.push(("scalar".into(), json_f64(f64::from(a.scalar))));
            Json::Object(fields)
        })
        .collect();

    let ops_json: Vec<Json> = session
        .applied
        .iter()
        .zip(&session.applied_ops)
        .map(|(a, op)| serialize_replay_op(a, op, &session.decoder_prefix, session.moe_layout))
        .collect();

    let per_layer_json = Json::Object(
        per_layer
            .into_iter()
            .map(|(l, n)| (l.to_string(), Json::from_u64(n as u64)))
            .collect(),
    );

    let root = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(2)),
        ("edit_count".into(), Json::from_u64(session.applied.len() as u64)),
        (
            "unique_weights_edited".into(),
            Json::from_u64(session.unique_weights_edited()),
        ),
        (
            "total_model_params".into(),
            Json::from_u64(session.total_model_params()),
        ),
        ("weights_edited_pct".into(), json_f64(session.weights_edited_pct())),
        ("per_layer_counts".into(), per_layer_json),
        ("targets".into(), Json::Array(targets_json)),
        ("applied".into(), Json::Array(applied_json)),
        ("ops".into(), Json::Array(ops_json)),
    ]);
    root.to_json()
}

/// Parsed replay entry from an `edits.json` (`schema_version: 2`) `ops[]` log.
#[derive(Clone, Debug)]
pub struct ParsedReplayOp {
    pub op: EditOp,
    pub safetensors_tensor_name: Option<String>,
    pub target_label: String,
}

fn item_target_label(item: &Json, fallback: &str) -> String {
    item.get("safetensors_tensor_name")
        .and_then(Json::as_str)
        .or_else(|| item.get("gguf_tensor_name").and_then(Json::as_str))
        .unwrap_or(fallback)
        .to_string()
}

/// Parse and validate an `edits.json` (`schema_version: 2`) text into ordered [`ParsedReplayOp`]s.
pub fn parse_edits_json_v2(text: &str) -> Result<Vec<ParsedReplayOp>> {
    let root = json::parse(text)?;
    let ver = root
        .get("schema_version")
        .or_else(|| root.get("session").and_then(|s| s.get("schema_version")));
    match ver.and_then(Json::as_u64) {
        Some(1) => {
            return Err(Error::Unsupported(
                "edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"
                    .into(),
            ));
        }
        None if root.get("targets").is_some()
            || root.get("applied").is_some()
            || root.get("session").is_some() =>
        {
            return Err(Error::Unsupported(
                "edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"
                    .into(),
            ));
        }
        Some(2) => {}
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "edits.json schema_version {other} is not supported; expected schema_version 2"
            )));
        }
        None => {
            return Err(Error::InvalidArgument(
                "edits.json: missing field schema_version".into(),
            ));
        }
    }

    let ops_val = root
        .get("ops")
        .or_else(|| root.get("session").and_then(|s| s.get("ops")))
        .ok_or_else(|| Error::InvalidArgument("edits.json: missing field ops".into()))?;
    let ops_arr = ops_val
        .as_array()
        .ok_or_else(|| Error::InvalidArgument("edits.json: ops must be an array".into()))?;

    let mut out = Vec::with_capacity(ops_arr.len());
    for (i, item) in ops_arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(Error::InvalidArgument(format!(
                "edits.json ops[{i}]: entry must be an object"
            )));
        }
        let req = |field: &str| -> Result<&Json> {
            item.get(field).filter(|v| !v.is_null()).ok_or_else(|| {
                Error::InvalidArgument(format!("edits.json ops[{i}]: missing field {field}"))
            })
        };
        let op_kind = req("op_kind")?
            .as_str()
            .ok_or_else(|| Error::InvalidArgument(format!("edits.json ops[{i}]: op_kind must be a string")))?;
        if !matches!(
            op_kind,
            "project_columns"
                | "scale_columns"
                | "scale_attention_head"
                | "add_rank1"
                | "project_expert_columns"
                | "scale_expert_columns"
                | "scale_expert_scalar"
                | "scale_expert_scalars_batch"
        ) {
            return Err(Error::InvalidArgument(format!(
                "edits.json ops[{i}]: unknown op_kind {op_kind:?}"
            )));
        }

        let req_usize = |field: &str| -> Result<usize> {
            req(field)?
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "edits.json ops[{i}]: field {field} must be a non-negative integer"
                    ))
                })
        };
        let req_f32_bits = |field: &str| -> Result<f32> {
            let bits = req(field)?
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "edits.json ops[{i}]: field {field} must be a u32 bit pattern"
                    ))
                })?;
            Ok(f32::from_bits(bits))
        };
        let req_bool = |field: &str| -> Result<bool> {
            req(field)?.as_bool().ok_or_else(|| {
                Error::InvalidArgument(format!("edits.json ops[{i}]: field {field} must be a boolean"))
            })
        };
        let req_usize_vec = |field: &str| -> Result<Vec<usize>> {
            req(field)?
                .as_array()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("edits.json ops[{i}]: field {field} must be an array"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "edits.json ops[{i}]: field {field} entries must be non-negative integers"
                            ))
                        })
                })
                .collect()
        };
        let req_f32_vec = |field: &str| -> Result<Vec<f32>> {
            req(field)?
                .as_array()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("edits.json ops[{i}]: field {field} must be an array"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| u32::try_from(u).ok())
                        .map(f32::from_bits)
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "edits.json ops[{i}]: field {field} entries must be u32 bit patterns"
                            ))
                        })
                })
                .collect()
        };
        let req_col_target = || -> Result<ColumnTarget> {
            let tk = req("target_kind")?.as_str().ok_or_else(|| {
                Error::InvalidArgument(format!("edits.json ops[{i}]: field target_kind must be a string"))
            })?;
            match tk {
                "attn_out" => Ok(ColumnTarget::AttnOut),
                "dense_mlp" => Ok(ColumnTarget::DenseMlp),
                "shared_expert" => Ok(ColumnTarget::SharedExpert),
                other => Err(Error::InvalidArgument(format!(
                    "edits.json ops[{i}]: target {} not found in model",
                    item_target_label(item, other)
                ))),
            }
        };
        let req_exp_target = || -> Result<ExpertTarget> {
            let tk = req("target_kind")?.as_str().ok_or_else(|| {
                Error::InvalidArgument(format!("edits.json ops[{i}]: field target_kind must be a string"))
            })?;
            match tk {
                "moe_down" => Ok(ExpertTarget::MoeDown),
                "moe_down_parallel" => Ok(ExpertTarget::Gemma4MoeDown),
                other => Err(Error::InvalidArgument(format!(
                    "edits.json ops[{i}]: target {} not found in model",
                    item_target_label(item, other)
                ))),
            }
        };

        let layer = req_usize("layer")?;
        let st_name = item
            .get("safetensors_tensor_name")
            .and_then(Json::as_str)
            .map(str::to_string);
        let fallback_label = format!("layer {layer} {op_kind}");
        let target_label = item_target_label(item, &fallback_label);

        let op = match op_kind {
            "project_columns" => EditOp::ProjectColumns {
                layer,
                target: req_col_target()?,
                cols: req_usize_vec("cols")?,
                dir_f32: req_f32_vec("dir_f32_bits")?,
                alpha: req_f32_bits("alpha_bits")?,
                norm_preserving: req_bool("norm_preserving")?,
            },
            "scale_columns" => EditOp::ScaleColumns {
                layer,
                target: req_col_target()?,
                cols: req_usize_vec("cols")?,
                scale: req_f32_bits("scale_bits")?,
            },
            "scale_attention_head" => EditOp::ScaleAttentionHead {
                layer,
                head: req_usize("head")?,
                scale: req_f32_bits("scale_bits")?,
            },
            "add_rank1" => EditOp::AddRank1 {
                layer,
                target: req_col_target()?,
                cols: req_usize_vec("cols")?,
                u_f32: req_f32_vec("u_f32_bits")?,
                v_f32: req_f32_vec("v_f32_bits")?,
                alpha: req_f32_bits("alpha_bits")?,
            },
            "project_expert_columns" => EditOp::ProjectExpertColumns {
                layer,
                target: req_exp_target()?,
                expert: req_usize("expert")?,
                cols: req_usize_vec("cols")?,
                dir_f32: req_f32_vec("dir_f32_bits")?,
                alpha: req_f32_bits("alpha_bits")?,
                norm_preserving: req_bool("norm_preserving")?,
            },
            "scale_expert_columns" => EditOp::ScaleExpertColumns {
                layer,
                target: req_exp_target()?,
                expert: req_usize("expert")?,
                cols: req_usize_vec("cols")?,
                scale: req_f32_bits("scale_bits")?,
            },
            "scale_expert_scalar" => EditOp::ScaleExpertScalar {
                layer,
                expert: req_usize("expert")?,
                scale: req_f32_bits("scale_bits")?,
            },
            "scale_expert_scalars_batch" => {
                let mult_arr = req("multipliers")?.as_array().ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "edits.json ops[{i}]: field multipliers must be an array"
                    ))
                })?;
                let mut multipliers = Vec::with_capacity(mult_arr.len());
                for pair in mult_arr {
                    let Some([e_val, s_val]) = pair.as_array() else {
                        return Err(Error::InvalidArgument(format!(
                            "edits.json ops[{i}]: multipliers entries must be [expert, scale_bits]"
                        )));
                    };
                    let e = e_val
                        .as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "edits.json ops[{i}]: multiplier expert must be an integer"
                            ))
                        })?;
                    let sb = s_val
                        .as_u64()
                        .and_then(|u| u32::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "edits.json ops[{i}]: multiplier scale_bits must be a u32"
                            ))
                        })?;
                    multipliers.push((e, f32::from_bits(sb)));
                }
                EditOp::ScaleExpertScalarsBatch { layer, multipliers }
            }
            _ => unreachable!(),
        };
        out.push(ParsedReplayOp { op, safetensors_tensor_name: st_name, target_label });
    }
    Ok(out)
}

fn moe_down_candidates(prefix: &str, layer: usize, expert: usize) -> ([String; 6], [String; 4]) {
    let lp = format!("{prefix}layers.{layer}");
    let whole = [
        format!("{lp}.mlp.experts.down_proj"),
        format!("{lp}.mlp.experts.down_proj.weight"),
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
    if let (Some(names), Some(st_name)) = (src_names, entry.safetensors_tensor_name.as_deref()) {
        let st_ok = if names.contains(st_name) {
            true
        } else {
            match &entry.op {
                EditOp::ProjectExpertColumns { layer, target: ExpertTarget::MoeDown, expert, .. }
                | EditOp::ScaleExpertColumns { layer, target: ExpertTarget::MoeDown, expert, .. } => {
                    let (w, s) = moe_down_candidates(&model.decoder_prefix, *layer, *expert);
                    w.iter().chain(s.iter()).any(|c| c == st_name)
                        && w.iter().chain(s.iter()).any(|c| names.contains(c))
                }
                EditOp::ProjectExpertColumns { layer, target: ExpertTarget::Gemma4MoeDown, .. }
                | EditOp::ScaleExpertColumns { layer, target: ExpertTarget::Gemma4MoeDown, .. } => {
                    let lp = format!("{}layers.{layer}", model.decoder_prefix);
                    let (a, b) = (format!("{lp}.experts.down_proj"), format!("{lp}.experts.down_proj.weight"));
                    (st_name == a || st_name == b) && (names.contains(&a) || names.contains(&b))
                }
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
        | EditOp::AddRank1 { layer, target, .. } => {
            if resolve_column_target(model, *layer, *target).is_err() {
                return Err(not_found());
            }
        }
        EditOp::ScaleAttentionHead { layer, .. } => {
            if let Some(ink) = &model.inkling2 {
                if *layer >= ink.layers.len() {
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
        | EditOp::ScaleExpertColumns { layer, target, .. } => match target {
            ExpertTarget::MoeDown => {
                if let Some(ink) = &model.inkling2 {
                    if *layer >= ink.layers.len() {
                        return Err(not_found());
                    }
                } else {
                    let Some(blk) = model.layers.get(*layer) else {
                        return Err(not_found());
                    };
                    if !matches!(blk.mlp, FeedForward::Moe(_)) {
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
    }
    Ok(())
}

/// Replay ordered `ops[]` from an `edits.json` (`schema_version: 2`) onto `model` using a fresh
/// [`WeightEditSession`], pre-validating all targets upfront and rolling back atomically on error.
pub fn replay_edits_json(
    model: &mut LlamaModel,
    src_dir: Option<&Path>,
    edits_json_text: &str,
) -> Result<WeightEditSession> {
    let parsed_ops = parse_edits_json_v2(edits_json_text)?;
    let src_names = match src_dir {
        Some(d) => Some(crate::finetune::export::read_patched_source_tensor_names(d)?),
        None => None,
    };
    for (idx, entry) in parsed_ops.iter().enumerate() {
        check_op_target_in_model(model, src_names.as_ref(), idx, entry)?;
    }
    super::mutate::check_wsp_supported(model)?;
    if model.inkling2.is_some() {
        let _ = super::mutate::detach_mapped_float_wsp_targets(model)?;
    }
    let mut session = WeightEditSession::new(model)?;
    session.snapshot();
    for entry in &parsed_ops {
        if let Err(e) = session.apply(model, &entry.op) {
            let _ = session.rollback(model);
            return Err(e);
        }
    }
    let _ = session.commit();
    Ok(session)
}

/// Collect deduplicated [`PatchTensor`]s for all applied edits in `session` against `model` and
/// `src_dir` (resolving 3-D fused `Whole` vs 2-D per-expert `Slice` MoE layouts and narrowing
/// Gemma 4 `F32` `down_exps_scale` back to on-disk `BF16`/`F16` `router.per_expert_scale` from
/// `src_dir` headers without calling `Weights::open_dir`).
pub fn collect_patched_tensors(
    model: &LlamaModel,
    src_dir: &Path,
    session: &WeightEditSession,
) -> Result<Vec<PatchTensor>> {
    let src_names = crate::finetune::export::read_patched_source_tensor_names(src_dir)?;
    let p = &model.decoder_prefix;
    let mut seen_names = HashSet::new();
    let mut patches = Vec::new();

    for edit in session.applied_edits() {
        let key = edit.target;
        let (w, expert_base, rows, in_f) = resolve_target_slice(model, key)?;
        let lp = format!("{p}layers.{}", key.layer());
        let (name, source) = match key {
            TargetKey::AttnOut(_) | TargetKey::DenseMlp(_) | TargetKey::SharedExpert(_) => {
                (key.hf_tensor_name(p, session.moe_layout), PatchSource::Whole(w.clone()))
            }
            TargetKey::Gemma4DownExpsScale(_) => {
                let name = key.hf_tensor_name(p, session.moe_layout);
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
            TargetKey::MoeDown(l, e) => {
                let (whole_cands, slice_cands) = moe_down_candidates(p, l, e);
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
                    let fallback = key.hf_tensor_name(p, session.moe_layout);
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
        };
        if seen_names.insert(name.clone()) {
            patches.push(PatchTensor { name, source });
        }
    }
    Ok(patches)
}
