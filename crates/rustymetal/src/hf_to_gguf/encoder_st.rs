//! SentenceTransformers (`modules.json`, `1_Pooling/config.json`, `2_Dense`..`4_Dense`,
//! `Normalize`) layout discovery and `dense_2..dense_4` tensor planning for encoder exports.

use super::encoder::EncParams;
use super::hybrid_moe::TensorSource;
use super::{HfArch, PlannedTensor, ferr, read_json, tensor_type, unsup};
use crate::bert::Pooling;
use crate::gguf::GgmlType;
use crate::json::Json;
use crate::safetensors::{SafeTensors, TensorInfo};
use crate::{Device, Result};
use std::path::{Component, Path, PathBuf};

fn validate_rel_subpath(rel: &str) -> Result<()> {
    let p = Path::new(rel);
    if p.is_absolute()
        || rel.contains('\\')
        || p.components().any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(ferr(format!("modules.json invalid module path {rel:?}")));
    }
    Ok(())
}

/// Extra SentenceTransformers files read during conversion of `dir`, for [`super::input_files`].
pub(super) fn st_extra_input_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![
        dir.join("modules.json"),
        dir.join("embedding_config.json"),
        dir.join("1_Pooling").join("config.json"),
    ];
    for d in ["2_Dense", "3_Dense", "4_Dense"] {
        out.push(dir.join(d).join("config.json"));
        out.push(dir.join(d).join("model.safetensors"));
    }
    if let Ok(j) = read_json(&dir.join("modules.json"))
        && let Some(arr) = j.as_array()
    {
        for item in arr {
            if let Some(rel) = item.get("path").and_then(Json::as_str).filter(|s| !s.is_empty())
                && validate_rel_subpath(rel).is_ok()
            {
                out.push(dir.join(rel).join("config.json"));
                out.push(dir.join(rel).join("model.safetensors"));
            }
        }
    }
    out
}

/// Existing `model.safetensors` shards inside SentenceTransformers `Dense` submodules, for
/// [`super::lossless_outtype`].
pub(super) fn st_dense_shard_paths(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(j) = read_json(&dir.join("modules.json"))
        && let Some(arr) = j.as_array()
    {
        for item in arr {
            let ty = item.get("type").and_then(Json::as_str).unwrap_or("");
            let rel = item.get("path").and_then(Json::as_str).unwrap_or("");
            if ty.ends_with("Dense") && !rel.is_empty() && validate_rel_subpath(rel).is_ok() {
                let p = dir.join(rel).join("model.safetensors");
                if p.is_file() {
                    out.push(p);
                }
            }
        }
    }
    out
}

pub(super) fn discover_st_and_plan_dense(
    dir: &Path,
    hp: &mut EncParams,
    outtype: GgmlType,
    shards: &mut Vec<SafeTensors>,
    tensors: &mut Vec<PlannedTensor>,
    sources: &mut Vec<TensorSource>,
) -> Result<()> {
    if dir.join("embedding_config.json").exists() {
        return Err(unsup(
            "sentence-transformers pooling (modules.json / embedding_config.json)",
        ));
    }
    let mut pool_cfg_path = dir.join("1_Pooling").join("config.json");
    let mut dense_rels: Vec<String> = Vec::new();
    let mods_path = dir.join("modules.json");
    if mods_path.exists() {
        let mj = read_json(&mods_path)?;
        let arr = mj.as_array().ok_or_else(|| ferr("modules.json must be a JSON array"))?;
        for item in arr {
            let ty = item
                .get("type")
                .and_then(Json::as_str)
                .ok_or_else(|| ferr("modules.json entry lacks string type"))?;
            let rel = match item.get("path").filter(|v| !v.is_null()) {
                None => "",
                Some(v) => v.as_str().ok_or_else(|| ferr("modules.json path must be a string"))?,
            };
            if !rel.is_empty() {
                validate_rel_subpath(rel)?;
            }
            if ty.ends_with("Transformer") {
                if !rel.is_empty() {
                    return Err(unsup(format!(
                        "SentenceTransformers Transformer at non-root path {rel:?}"
                    )));
                }
            } else if ty.ends_with("Pooling") {
                if !rel.is_empty() {
                    pool_cfg_path = dir.join(rel).join("config.json");
                }
            } else if ty.ends_with("Normalize") {
                hp.normalize_by_default = true;
            } else if ty.ends_with("Dense") {
                if rel.is_empty() {
                    return Err(ferr("SentenceTransformers Dense module has empty path"));
                }
                dense_rels.push(rel.to_string());
            } else {
                return Err(unsup(format!("SentenceTransformers module type {ty:?}")));
            }
        }
    }
    if dense_rels.len() > 3 {
        return Err(unsup(format!(
            "SentenceTransformers has {} Dense layers (at most 3 supported: dense_2..dense_4)",
            dense_rels.len()
        )));
    }
    if pool_cfg_path.is_file() {
        let pj = read_json(&pool_cfg_path)?;
        for bad in [
            "pooling_mode_max_tokens",
            "pooling_mode_mean_sqrt_len_tokens",
            "pooling_mode_weightedmean_tokens",
        ] {
            if pj.get(bad).and_then(Json::as_bool) == Some(true) {
                return Err(unsup(format!("SentenceTransformers pooling {bad} = true")));
            }
        }
        if let Some(pm) = pj.get("pooling_mode").filter(|v| !v.is_null()) {
            let s = pm.as_str().ok_or_else(|| ferr("1_Pooling pooling_mode must be a string"))?;
            hp.default_pooling = match s {
                "none" => Pooling::None,
                "mean" => Pooling::Mean,
                "cls" => Pooling::Cls,
                "lasttoken" | "last" => Pooling::Last,
                other => return Err(unsup(format!("SentenceTransformers pooling_mode {other:?}"))),
            };
        } else if pj.get("pooling_mode_mean_tokens").and_then(Json::as_bool) == Some(true) {
            hp.default_pooling = Pooling::Mean;
        } else if pj.get("pooling_mode_cls_token").and_then(Json::as_bool) == Some(true) {
            hp.default_pooling = Pooling::Cls;
        } else if pj.get("pooling_mode_lasttoken").and_then(Json::as_bool) == Some(true) {
            hp.default_pooling = Pooling::Last;
        } else if pj.get("pooling_mode_mean_tokens").and_then(Json::as_bool) == Some(false)
            && pj.get("pooling_mode_cls_token").and_then(Json::as_bool) == Some(false)
            && pj.get("pooling_mode_lasttoken").and_then(Json::as_bool) == Some(false)
        {
            hp.default_pooling = Pooling::None;
        }
    }
    if hp.arch == HfArch::T5Encoder && hp.default_pooling != Pooling::Mean {
        return Err(unsup("T5Encoder GGUF supports Mean pooling only"));
    }

    for (idx, rel) in dense_rels.iter().enumerate() {
        let k = idx + 2;
        let dd = dir.join(rel);
        let dc_path = dd.join("config.json");
        if dc_path.is_file() {
            let dj = read_json(&dc_path)?;
            if let Some(v) = dj.get("activation_function").filter(|v| !v.is_null()) {
                let act = v
                    .as_str()
                    .ok_or_else(|| ferr("Dense activation_function must be a string"))?;
                if !act.is_empty() && !act.ends_with("Identity") {
                    return Err(unsup(format!("Dense activation_function {act:?}")));
                }
            }
        }
        let st_path = dd.join("model.safetensors");
        if !st_path.is_file() {
            return Err(ferr(format!("missing SentenceTransformers Dense weights {}", st_path.display())));
        }
        let st = SafeTensors::open(&st_path, Device::Cpu)?;
        let si = shards.len();
        let mut infos: Vec<TensorInfo> = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        let mut saw_weight = false;
        for t in infos {
            let gg_name = match t.name.as_str() {
                "linear.weight" => {
                    if t.shape.len() != 2 {
                        return Err(ferr(format!("{rel}/linear.weight must be 2-D, got {:?}", t.shape)));
                    }
                    saw_weight = true;
                    format!("dense_{k}.weight")
                }
                "linear.bias" => {
                    if t.shape.len() != 1 {
                        return Err(ferr(format!("{rel}/linear.bias must be 1-D, got {:?}", t.shape)));
                    }
                    format!("dense_{k}.bias")
                }
                other => {
                    return Err(unsup(format!(
                        "tensor {other:?} in {rel}/model.safetensors has no GGUF counterpart"
                    )));
                }
            };
            if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(unsup(format!("tensor {rel}/{} has dtype {}", t.name, t.dtype)));
            }
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let ty = tensor_type(&gg_name, dims.len(), outtype);
            tensors.push(PlannedTensor {
                hf_name: format!("{rel}/{}", t.name),
                name: gg_name,
                dims,
                src_dtype: t.dtype,
                ty,
            });
            sources.push(TensorSource::Direct { shard: si, hf_name: t.name });
        }
        if !saw_weight {
            return Err(ferr(format!("{rel}/model.safetensors lacks linear.weight")));
        }
        shards.push(st);
    }
    Ok(())
}
