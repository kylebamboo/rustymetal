//! Deterministic `edits.json` (`schema_version: 2`) serialization, `TargetKey::hf_tensor_name`
//! mapping, bit-exact `ops[]` replay, and patched safetensors tensor collection for
//! [`super::WeightEditSession`].

use super::ops::{ColumnTarget, EditOp, ExpertTarget, TargetKey};
use super::report_v3::{hash_v3_op, parse_v3_op, push_v3_op_fields};
use super::session::WeightEditSession;
use crate::json::{self, Json};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

pub use super::report_replay::{collect_patched_tensors, replay_edits_json};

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
        self.hf_tensor_name_for(prefix, layout, false)
    }

    /// Canonical Hugging Face safetensors tensor name for this editable target under `prefix`,
    /// emitting Inkling 2's `{lp}.attn.wo_ud.weight` and `{lp}.mlp.experts.w2_weight` when
    /// `is_inkling2 == true`.
    pub fn hf_tensor_name_for(
        self,
        prefix: &str,
        layout: MoeTensorLayout,
        is_inkling2: bool,
    ) -> String {
        let l = self.layer();
        let lp = format!("{prefix}layers.{l}");
        match self {
            TargetKey::AttnOut(_) => {
                if is_inkling2 {
                    format!("{lp}.attn.wo_ud.weight")
                } else {
                    format!("{lp}.self_attn.o_proj.weight")
                }
            }
            TargetKey::LinearAttnOut(_) => format!("{lp}.linear_attn.out_proj.weight"),
            TargetKey::DenseMlp(_) => format!("{lp}.mlp.down_proj.weight"),
            TargetKey::SharedExpert(_) => format!("{lp}.mlp.shared_expert.down_proj.weight"),
            TargetKey::Gemma4MoeDown(_, _) => format!("{lp}.experts.down_proj"),
            TargetKey::MoeDown(_, e) => {
                if is_inkling2 {
                    format!("{lp}.mlp.experts.w2_weight")
                } else {
                    match layout {
                        MoeTensorLayout::FusedV5 => format!("{lp}.mlp.experts.down_proj"),
                        MoeTensorLayout::PerExpert => {
                            format!("{lp}.mlp.experts.{e}.down_proj.weight")
                        }
                    }
                }
            }
            TargetKey::Gemma4DownExpsScale(_) => format!("{lp}.router.per_expert_scale"),
            TargetKey::PleTable(0) => "per_layer_token_embd.weight".to_string(),
            TargetKey::PleTable(id) => format!("blk.{id}.per_layer_token_embd.weight"),
        }
    }

    /// Like [`TargetKey::hf_tensor_name_for`], emitting plural
    /// `{prefix}layers.{l}.mlp.shared_experts.down_proj.weight` when `shared_plural == true`.
    pub(crate) fn hf_tensor_name_with_shared(
        self,
        prefix: &str,
        layout: MoeTensorLayout,
        is_inkling2: bool,
        shared_plural: bool,
    ) -> String {
        if shared_plural && matches!(self, TargetKey::SharedExpert(_)) {
            format!("{prefix}layers.{}.mlp.shared_experts.down_proj.weight", self.layer())
        } else {
            self.hf_tensor_name_for(prefix, layout, is_inkling2)
        }
    }
}

fn json_f64(v: f64) -> Json {
    Json::from_f64(v).unwrap_or(Json::Null)
}

fn bits_array(vals: &[f32]) -> Json {
    Json::Array(vals.iter().map(|&x| Json::from_u64(u64::from(x.to_bits()))).collect())
}

fn gguf_tensor_name_for(key: TargetKey, is_lfm2: bool) -> String {
    if !is_lfm2 {
        return key.gguf_tensor_name();
    }
    let b = key.layer() / 2;
    match key {
        TargetKey::AttnOut(_) => format!("blk.{b}.attn_output.weight"),
        TargetKey::LinearAttnOut(_) => format!("blk.{b}.shortconv.out_proj.weight"),
        TargetKey::DenseMlp(_) => format!("blk.{b}.ffn_down.weight"),
        TargetKey::SharedExpert(_) => format!("blk.{b}.ffn_down_shexp.weight"),
        TargetKey::MoeDown(_, _) | TargetKey::Gemma4MoeDown(_, _) => {
            format!("blk.{b}.ffn_down_exps.weight")
        }
        _ => key.gguf_tensor_name(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn serialize_replay_op(
    applied: &super::session::AppliedEdit,
    op: &EditOp,
    prefix: &str,
    layout: MoeTensorLayout,
    is_inkling2: bool,
    is_lfm2: bool,
    shared_plural: bool,
) -> Json {
    let key = applied.target;
    let mut fields = vec![
        ("op_kind".into(), Json::String(applied.op_kind.into())),
        ("layer".into(), Json::from_u64(key.layer() as u64)),
        ("target_kind".into(), Json::String(key.kind_name().into())),
        (
            "safetensors_tensor_name".into(),
            Json::String(key.hf_tensor_name_with_shared(prefix, layout, is_inkling2, shared_plural)),
        ),
        ("gguf_tensor_name".into(), Json::String(gguf_tensor_name_for(key, is_lfm2))),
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
        other => {
            let _ = push_v3_op_fields(&mut fields, other);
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

    let is_lfm2 = session.is_lfm2();
    let targets_json: Vec<Json> = per_target_cols
        .into_iter()
        .map(|(key, cols)| {
            let mut fields = vec![
                ("layer".into(), Json::from_u64(key.layer() as u64)),
                ("target_kind".into(), Json::String(key.kind_name().into())),
                ("gguf_tensor_name".into(), Json::String(gguf_tensor_name_for(key, is_lfm2))),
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
                ("gguf_tensor_name".into(), Json::String(gguf_tensor_name_for(a.target, is_lfm2))),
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

    let is_inkling2 = session.is_inkling2();
    let ops_json: Vec<Json> = session
        .applied
        .iter()
        .zip(&session.applied_ops)
        .map(|(a, op)| {
            serialize_replay_op(
                a,
                op,
                &session.decoder_prefix,
                session.moe_layout,
                is_inkling2,
                is_lfm2,
                session.shared_expert_plural_layers.contains(&a.target.layer()),
            )
        })
        .collect();

    let per_layer_json = Json::Object(
        per_layer
            .into_iter()
            .map(|(l, n)| (l.to_string(), Json::from_u64(n as u64)))
            .collect(),
    );

    let has_v3_ops = session.applied_ops.iter().any(|op| {
        matches!(
            op,
            EditOp::AddLowRank { .. } | EditOp::AddExpertLowRank { .. } | EditOp::DampPleRows { .. }
        )
    });
    let schema_ver: u64 = if has_v3_ops { 3 } else { 2 };

    let root = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(schema_ver)),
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

/// Parse and validate an `edits.json` (`schema_version: 2` or `3`) text into ordered [`ParsedReplayOp`]s.
pub fn parse_edits_json_v2(text: &str) -> Result<Vec<ParsedReplayOp>> {
    let root = json::parse(text)?;
    let ver = root
        .get("schema_version")
        .or_else(|| root.get("session").and_then(|s| s.get("schema_version")));
    let allow_v3 = match ver.and_then(Json::as_u64) {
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
        Some(2) => false,
        Some(3) => true,
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "edits.json schema_version {other} is not supported; expected schema_version 2 or 3"
            )));
        }
        None => {
            return Err(Error::InvalidArgument(
                "edits.json: missing field schema_version".into(),
            ));
        }
    };

    let ops_val = root
        .get("ops")
        .or_else(|| root.get("session").and_then(|s| s.get("ops")))
        .ok_or_else(|| Error::InvalidArgument("edits.json: missing field ops".into()))?;
    let ops_arr = ops_val
        .as_array()
        .ok_or_else(|| Error::InvalidArgument("edits.json: ops must be an array".into()))?;
    parse_ops_array(ops_arr, "edits.json", allow_v3)
}

/// Deterministic SHA-256 digest of a canonical ordered `EditOp` slice (`"rustymetal-wsp-ops-v1\0"`).
pub fn canonical_ops_digest(ops: &[EditOp]) -> [u8; 32] {
    let mut h = crate::sha256::Sha256::new();
    h.update(b"rustymetal-wsp-ops-v1\0");
    h.update_u64_le(ops.len() as u64);
    let feed_cols = |h: &mut crate::sha256::Sha256, cols: &[usize]| {
        h.update_u64_le(cols.len() as u64);
        for &c in cols {
            h.update_u64_le(c as u64);
        }
    };
    let feed_f32s = |h: &mut crate::sha256::Sha256, vals: &[f32]| {
        h.update_u64_le(vals.len() as u64);
        for &v in vals {
            h.update_u32_le(v.to_bits());
        }
    };
    let feed_col_target = |h: &mut crate::sha256::Sha256, t: ColumnTarget| {
        let code: u8 = match t {
            ColumnTarget::AttnOut => 0,
            ColumnTarget::DenseMlp => 1,
            ColumnTarget::SharedExpert => 2,
            ColumnTarget::LinearAttnOut => 3,
        };
        h.update(&[code]);
    };
    let feed_exp_target = |h: &mut crate::sha256::Sha256, t: ExpertTarget| {
        let code: u8 = match t {
            ExpertTarget::MoeDown => 0,
            ExpertTarget::Gemma4MoeDown => 1,
        };
        h.update(&[code]);
    };
    for op in ops {
        match op {
            EditOp::ProjectColumns { layer, target, cols, dir_f32, alpha, norm_preserving } => {
                h.update(&[1]);
                h.update_u64_le(*layer as u64);
                feed_col_target(&mut h, *target);
                feed_cols(&mut h, cols);
                feed_f32s(&mut h, dir_f32);
                h.update_u32_le(alpha.to_bits());
                h.update(&[u8::from(*norm_preserving)]);
            }
            EditOp::ScaleColumns { layer, target, cols, scale } => {
                h.update(&[2]);
                h.update_u64_le(*layer as u64);
                feed_col_target(&mut h, *target);
                feed_cols(&mut h, cols);
                h.update_u32_le(scale.to_bits());
            }
            EditOp::ScaleAttentionHead { layer, head, scale } => {
                h.update(&[3]);
                h.update_u64_le(*layer as u64);
                h.update_u64_le(*head as u64);
                h.update_u32_le(scale.to_bits());
            }
            EditOp::AddRank1 { layer, target, cols, u_f32, v_f32, alpha } => {
                h.update(&[4]);
                h.update_u64_le(*layer as u64);
                feed_col_target(&mut h, *target);
                feed_cols(&mut h, cols);
                feed_f32s(&mut h, u_f32);
                feed_f32s(&mut h, v_f32);
                h.update_u32_le(alpha.to_bits());
            }
            EditOp::ProjectExpertColumns {
                layer,
                target,
                expert,
                cols,
                dir_f32,
                alpha,
                norm_preserving,
            } => {
                h.update(&[5]);
                h.update_u64_le(*layer as u64);
                feed_exp_target(&mut h, *target);
                h.update_u64_le(*expert as u64);
                feed_cols(&mut h, cols);
                feed_f32s(&mut h, dir_f32);
                h.update_u32_le(alpha.to_bits());
                h.update(&[u8::from(*norm_preserving)]);
            }
            EditOp::ScaleExpertColumns { layer, target, expert, cols, scale } => {
                h.update(&[6]);
                h.update_u64_le(*layer as u64);
                feed_exp_target(&mut h, *target);
                h.update_u64_le(*expert as u64);
                feed_cols(&mut h, cols);
                h.update_u32_le(scale.to_bits());
            }
            EditOp::ScaleExpertScalar { layer, expert, scale } => {
                h.update(&[7]);
                h.update_u64_le(*layer as u64);
                h.update_u64_le(*expert as u64);
                h.update_u32_le(scale.to_bits());
            }
            EditOp::ScaleExpertScalarsBatch { layer, multipliers } => {
                h.update(&[8]);
                h.update_u64_le(*layer as u64);
                h.update_u64_le(multipliers.len() as u64);
                for &(e, m) in multipliers {
                    h.update_u64_le(e as u64);
                    h.update_u32_le(m.to_bits());
                }
            }
            other => {
                let _ = hash_v3_op(&mut h, other);
            }
        }
    }
    h.finalize()
}

/// Deterministic SHA-256 digest of a canonical ordered `EditOp` slice together with its effective
/// `collinearity_floor`.
///
/// Matches [`canonical_ops_digest`] byte-for-byte when
/// `collinearity_floor.to_bits() == DEFAULT_COLLINEARITY_FLOOR.to_bits()`, and domain-separates
/// `(ops_digest, collinearity_floor.to_bits())` (`"rustymetal-wsp-patch-v1\0"`) otherwise so
/// serving KV-cache fingerprints distinguish non-default floors that can alter norm-preserving
/// projection weight bits.
pub fn canonical_patch_digest(ops: &[EditOp], collinearity_floor: f64) -> [u8; 32] {
    let ops_digest = canonical_ops_digest(ops);
    if collinearity_floor.to_bits() == super::session::DEFAULT_COLLINEARITY_FLOOR.to_bits() {
        return ops_digest;
    }
    let mut h = crate::sha256::Sha256::new();
    h.update(b"rustymetal-wsp-patch-v1\0");
    h.update(&ops_digest);
    h.update_u64_le(collinearity_floor.to_bits());
    h.finalize()
}

pub(crate) fn parse_ops_array(
    ops_arr: &[Json],
    label: &str,
    allow_v3: bool,
) -> Result<Vec<ParsedReplayOp>> {
    let mut out = Vec::with_capacity(ops_arr.len());
    for (i, item) in ops_arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(Error::InvalidArgument(format!(
                "{label} ops[{i}]: entry must be an object"
            )));
        }
        let req = |field: &str| -> Result<&Json> {
            item.get(field).filter(|v| !v.is_null()).ok_or_else(|| {
                Error::InvalidArgument(format!("{label} ops[{i}]: missing field {field}"))
            })
        };
        let op_kind = req("op_kind")?
            .as_str()
            .ok_or_else(|| Error::InvalidArgument(format!("{label} ops[{i}]: op_kind must be a string")))?;
        if !allow_v3 {
            if matches!(op_kind, "add_low_rank" | "add_expert_low_rank") {
                return Err(Error::Unsupported(format!(
                    "{label} ops[{i}]: add_low_rank requires schema_version 3"
                )));
            }
            if op_kind == "damp_ple_rows" {
                return Err(Error::Unsupported(format!(
                    "{label} ops[{i}]: damp_ple_rows requires schema_version 3"
                )));
            }
        }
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
                | "add_low_rank"
                | "add_expert_low_rank"
                | "damp_ple_rows"
        ) {
            return Err(Error::InvalidArgument(format!(
                "{label} ops[{i}]: unknown op_kind {op_kind:?}"
            )));
        }

        let req_usize = |field: &str| -> Result<usize> {
            req(field)?
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{label} ops[{i}]: field {field} must be a non-negative integer"
                    ))
                })
        };
        let req_f32_bits = |field: &str| -> Result<f32> {
            let bits = req(field)?
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{label} ops[{i}]: field {field} must be a u32 bit pattern"
                    ))
                })?;
            Ok(f32::from_bits(bits))
        };
        let req_bool = |field: &str| -> Result<bool> {
            req(field)?.as_bool().ok_or_else(|| {
                Error::InvalidArgument(format!("{label} ops[{i}]: field {field} must be a boolean"))
            })
        };
        let req_usize_vec = |field: &str| -> Result<Vec<usize>> {
            req(field)?
                .as_array()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: field {field} must be an array"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "{label} ops[{i}]: field {field} entries must be non-negative integers"
                            ))
                        })
                })
                .collect()
        };
        let req_f32_vec = |field: &str| -> Result<Vec<f32>> {
            req(field)?
                .as_array()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: field {field} must be an array"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|u| u32::try_from(u).ok())
                        .map(f32::from_bits)
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "{label} ops[{i}]: field {field} entries must be u32 bit patterns"
                            ))
                        })
                })
                .collect()
        };
        let req_col_target = || -> Result<ColumnTarget> {
            let tk = req("target_kind")?.as_str().ok_or_else(|| {
                Error::InvalidArgument(format!("{label} ops[{i}]: field target_kind must be a string"))
            })?;
            match tk {
                "attn_out" => Ok(ColumnTarget::AttnOut),
                "linear_attn_out" => Ok(ColumnTarget::LinearAttnOut),
                "dense_mlp" => Ok(ColumnTarget::DenseMlp),
                "shared_expert" | "shared_experts" => Ok(ColumnTarget::SharedExpert),
                other => Err(Error::InvalidArgument(format!(
                    "{label} ops[{i}]: target {} not found in model",
                    item_target_label(item, other)
                ))),
            }
        };
        let req_exp_target = || -> Result<ExpertTarget> {
            let tk = req("target_kind")?.as_str().ok_or_else(|| {
                Error::InvalidArgument(format!("{label} ops[{i}]: field target_kind must be a string"))
            })?;
            match tk {
                "moe_down" => Ok(ExpertTarget::MoeDown),
                "moe_down_parallel" => Ok(ExpertTarget::Gemma4MoeDown),
                other => Err(Error::InvalidArgument(format!(
                    "{label} ops[{i}]: target {} not found in model",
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
                        "{label} ops[{i}]: field multipliers must be an array"
                    ))
                })?;
                let mut multipliers = Vec::with_capacity(mult_arr.len());
                for pair in mult_arr {
                    let Some([e_val, s_val]) = pair.as_array() else {
                        return Err(Error::InvalidArgument(format!(
                            "{label} ops[{i}]: multipliers entries must be [expert, scale_bits]"
                        )));
                    };
                    let e = e_val
                        .as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "{label} ops[{i}]: multiplier expert must be an integer"
                            ))
                        })?;
                    let sb = s_val
                        .as_u64()
                        .and_then(|u| u32::try_from(u).ok())
                        .ok_or_else(|| {
                            Error::InvalidArgument(format!(
                                "{label} ops[{i}]: multiplier scale_bits must be a u32"
                            ))
                        })?;
                    multipliers.push((e, f32::from_bits(sb)));
                }
                EditOp::ScaleExpertScalarsBatch { layer, multipliers }
            }
            "add_low_rank" | "add_expert_low_rank" | "damp_ple_rows" => parse_v3_op(
                op_kind,
                item,
                layer,
                label,
                i,
                &req_col_target,
                &req_exp_target,
            )?,
            _ => unreachable!(),
        };
        out.push(ParsedReplayOp { op, safetensors_tensor_name: st_name, target_label });
    }
    Ok(out)
}
