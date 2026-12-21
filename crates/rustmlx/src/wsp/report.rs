//! Deterministic `edits.json` serialization for [`super::WeightEditSession`].

use super::ops::TargetKey;
use super::session::WeightEditSession;
use crate::json::Json;
use std::collections::{BTreeMap, BTreeSet};

fn json_f64(v: f64) -> Json {
    Json::from_f64(v).unwrap_or(Json::Null)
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

    let per_layer_json = Json::Object(
        per_layer
            .into_iter()
            .map(|(l, n)| (l.to_string(), Json::from_u64(n as u64)))
            .collect(),
    );

    let root = Json::Object(vec![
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
    ]);
    root.to_json()
}
