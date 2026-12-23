//! Header-only base-model metadata inspection (`config.json` / shard headers / `Gguf::open_external_header`)
//! and exact low-rank factor extraction from `edits.json` / `session_state.json` ops (zero GPU).

use super::super::io::{
    detect_loop_layers_from_config, discover_shards_and_map, read_config_num_layers,
};
use super::super::targets::{
    EditModule, candidate_gguf_names, candidate_weight_names, check_safe_edit_target,
};
use super::super::{EditBundleEntry, EditRegionScale};
use crate::gguf::{Gguf, Value};
use crate::json::{self, Json};
use crate::safetensors::parse_header_from_file;
use crate::wsp::ops::{EditOp, NORM_PRESERVE_MAX_RATIO, dot_f64, norm_f64, normalize_f64};
use crate::wsp::report::ParsedReplayOp;
use crate::wsp::session::DEFAULT_COLLINEARITY_FLOOR;
use crate::wsp::verify_quant::{read_gguf_column_streaming, read_safetensors_column_streaming};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub(super) enum BaseModelHeaders {
    SafetensorsDir {
        dir: PathBuf,
        weight_map: HashMap<String, String>,
        shapes: HashMap<String, [usize; 2]>,
        num_hidden_layers: Option<usize>,
        loop_layers: Option<Range<usize>>,
        head_dim: Option<usize>,
        decoder_prefix: String,
        shared_plural: bool,
        gguf_arch: String,
    },
    GgufFile {
        path: PathBuf,
        gguf: Gguf,
        num_hidden_layers: Option<usize>,
        head_dim: Option<usize>,
        decoder_prefix: String,
        gguf_arch: String,
    },
}

fn map_model_type_to_gguf_arch(model_type: &str) -> String {
    match model_type {
        "qwen2" => "qwen2",
        "qwen2_moe" => "qwen2moe",
        "qwen3" => "qwen3",
        "qwen3_moe" => "qwen3moe",
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" => "qwen35",
        "mistral" | "mistral3" => "llama",
        "glm4" | "glm4_moe" | "glm5" | "glm_loop" => "glm4",
        "deepseek_v2" | "deepseek_v3" => "deepseek2",
        "gemma4" | "gemma4_text" => "gemma4",
        "llama" => "llama",
        other => other,
    }
    .to_string()
}

pub(super) fn open_base_headers(model_path: &Path) -> Result<BaseModelHeaders> {
    if model_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let gguf = Gguf::open_external_header(model_path)?;
        let arch = gguf
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("llama")
            .to_string();
        let num_hidden_layers = gguf
            .get(&format!("{arch}.block_count"))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let head_dim = gguf
            .get(&format!("{arch}.attention.key_length"))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .or_else(|| {
                let d = gguf.get(&format!("{arch}.embedding_length")).and_then(Value::as_u64)?;
                let h = gguf.get(&format!("{arch}.attention.head_count")).and_then(Value::as_u64)?;
                (h > 0).then(|| (d / h) as usize)
            });
        return Ok(BaseModelHeaders::GgufFile {
            path: model_path.to_path_buf(),
            gguf,
            num_hidden_layers,
            head_dim,
            decoder_prefix: "model.".to_string(),
            gguf_arch: arch,
        });
    }

    if !model_path.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "wsp export: --model {} must be a safetensors directory or .gguf file",
            model_path.display()
        )));
    }
    let (_shards, weight_map) = discover_shards_and_map(model_path)?;
    let num_hidden_layers = read_config_num_layers(model_path);
    let loop_layers = detect_loop_layers_from_config(model_path);
    let decoder_prefix = if weight_map.keys().any(|k| k.starts_with("model.language_model.layers.")) {
        "model.language_model.".to_string()
    } else {
        "model.".to_string()
    };
    let shared_plural = weight_map.keys().any(|k| k.contains(".mlp.shared_experts."));

    let (head_dim, gguf_arch) = match std::fs::read_to_string(model_path.join("config.json"))
        .ok()
        .and_then(|raw| json::parse(&raw).ok())
    {
        Some(j) => {
            let root = j.get("text_config").unwrap_or(&j);
            let hd = root
                .get("head_dim")
                .and_then(Json::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .or_else(|| {
                    let d = root.get("hidden_size").and_then(Json::as_u64)?;
                    let h = root.get("num_attention_heads").and_then(Json::as_u64)?;
                    (h > 0).then(|| (d / h) as usize)
                });
            let mt = root
                .get("model_type")
                .or_else(|| j.get("model_type"))
                .and_then(Json::as_str)
                .unwrap_or("llama");
            (hd, map_model_type_to_gguf_arch(mt))
        }
        None => (None, "llama".to_string()),
    };

    Ok(BaseModelHeaders::SafetensorsDir {
        dir: model_path.to_path_buf(),
        weight_map,
        shapes: HashMap::new(),
        num_hidden_layers,
        loop_layers,
        head_dim,
        decoder_prefix,
        shared_plural,
        gguf_arch,
    })
}

impl BaseModelHeaders {
    pub(super) fn num_hidden_layers(&self) -> Option<usize> {
        match self {
            BaseModelHeaders::SafetensorsDir { num_hidden_layers, .. }
            | BaseModelHeaders::GgufFile { num_hidden_layers, .. } => *num_hidden_layers,
        }
    }

    pub(super) fn loop_layers(&self) -> Option<Range<usize>> {
        match self {
            BaseModelHeaders::SafetensorsDir { loop_layers, .. } => loop_layers.clone(),
            BaseModelHeaders::GgufFile { .. } => None,
        }
    }

    pub(super) fn head_dim(&self) -> Option<usize> {
        match self {
            BaseModelHeaders::SafetensorsDir { head_dim, .. }
            | BaseModelHeaders::GgufFile { head_dim, .. } => *head_dim,
        }
    }

    pub(super) fn decoder_prefix(&self) -> &str {
        match self {
            BaseModelHeaders::SafetensorsDir { decoder_prefix, .. }
            | BaseModelHeaders::GgufFile { decoder_prefix, .. } => decoder_prefix,
        }
    }

    pub(super) fn shared_plural(&self) -> bool {
        match self {
            BaseModelHeaders::SafetensorsDir { shared_plural, .. } => *shared_plural,
            BaseModelHeaders::GgufFile { .. } => false,
        }
    }

    pub(super) fn gguf_arch(&self) -> &str {
        match self {
            BaseModelHeaders::SafetensorsDir { gguf_arch, .. }
            | BaseModelHeaders::GgufFile { gguf_arch, .. } => gguf_arch,
        }
    }

    fn resolve_shape_and_name(&mut self, layer: usize, module: EditModule) -> Result<(String, usize, usize)> {
        match self {
            BaseModelHeaders::SafetensorsDir { dir, weight_map, shapes, .. } => {
                let cands = candidate_weight_names(layer, module);
                let (name, shard) = cands
                    .iter()
                    .find_map(|c| weight_map.get(c).map(|s| (c.clone(), s.clone())))
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "wsp export: layer{layer}.{} not found in safetensors checkpoint (tried {cands:?})",
                            module.hf_name()
                        ))
                    })?;
                if !shapes.contains_key(&name) {
                    let shard_path = std::fs::canonicalize(dir.join(&shard))
                        .map_err(|e| Error::Io(format!("{}: {e}", dir.join(&shard).display())))?;
                    let (_, tensors, _) = parse_header_from_file(&shard_path)?;
                    for t in tensors {
                        if t.shape.len() == 2 {
                            shapes.insert(t.name, [t.shape[0], t.shape[1]]);
                        }
                    }
                }
                let &[out_f, in_f] = shapes.get(&name).ok_or_else(|| {
                    Error::Format(format!("wsp export: tensor {name:?} is not a 2-D matrix"))
                })?;
                Ok((name, out_f, in_f))
            }
            BaseModelHeaders::GgufFile { gguf, .. } => {
                let cands = candidate_gguf_names(layer, module);
                let (name, info) = cands
                    .iter()
                    .find_map(|c| gguf.info(c).map(|i| (c.clone(), i)))
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "wsp export: layer{layer}.{} not found in GGUF checkpoint (tried {cands:?})",
                            module.hf_name()
                        ))
                    })?;
                if info.dims.len() != 2 {
                    return Err(Error::Format(format!(
                        "wsp export: GGUF tensor {name:?} expected 2-D dims, got {:?}",
                        info.dims
                    )));
                }
                Ok((name, info.dims[1], info.dims[0]))
            }
        }
    }

    fn read_column(&self, tensor_name: &str, col: usize) -> Result<Vec<f64>> {
        match self {
            BaseModelHeaders::SafetensorsDir { dir, .. } => {
                read_safetensors_column_streaming(dir, &[(tensor_name.to_string(), 0)], col)
            }
            BaseModelHeaders::GgufFile { path, gguf, .. } => {
                read_gguf_column_streaming(path, gguf, tensor_name, 0, col)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_factor_pair(
    out_f: usize,
    in_f: usize,
    acc_rank: &mut usize,
    acc_p: &mut Vec<f64>,
    acc_q: &mut Vec<f64>,
    add_rank: usize,
    add_p: &[f64],
    add_q: &[f64],
) {
    let old_r = *acc_rank;
    let new_r = old_r + add_rank;
    let mut next_p = vec![0.0_f64; out_f * new_r];
    for row in 0..out_f {
        for a in 0..old_r {
            next_p[row * new_r + a] = acc_p[row * old_r + a];
        }
        for a in 0..add_rank {
            next_p[row * new_r + old_r + a] = add_p[row * add_rank + a];
        }
    }
    let mut next_q = vec![0.0_f64; in_f * new_r];
    for row in 0..in_f {
        for a in 0..old_r {
            next_q[row * new_r + a] = acc_q[row * old_r + a];
        }
        for a in 0..add_rank {
            next_q[row * new_r + old_r + a] = add_q[row * add_rank + a];
        }
    }
    *acc_rank = new_r;
    *acc_p = next_p;
    *acc_q = next_q;
}

pub(super) fn ops_to_scaled_entries(
    ops: &[ParsedReplayOp],
    headers: &mut BaseModelHeaders,
    region_scale: &EditRegionScale,
    include_mtp: bool,
) -> Result<Vec<EditBundleEntry>> {
    let num_layers = headers.num_hidden_layers();
    let mut grouped: BTreeMap<(usize, EditModule), Vec<&EditOp>> = BTreeMap::new();

    for (idx, item) in ops.iter().enumerate() {
        if let Some(st_name) = item.safetensors_tensor_name.as_deref() {
            let _ = check_safe_edit_target(st_name, false)?;
        }
        let (layer, module) = match &item.op {
            EditOp::AddLowRank { layer, target, .. }
            | EditOp::AddRank1 { layer, target, .. }
            | EditOp::ProjectColumns { layer, target, .. }
            | EditOp::ScaleColumns { layer, target, .. } => {
                (*layer, EditModule::from_column_target(*target))
            }
            EditOp::ScaleAttentionHead { layer, .. } => (*layer, EditModule::AttnOut),
            EditOp::ProjectExpertColumns { .. }
            | EditOp::ScaleExpertColumns { .. }
            | EditOp::AddExpertLowRank { .. }
            | EditOp::ScaleExpertScalar { .. }
            | EditOp::ScaleExpertScalarsBatch { .. } => {
                return Err(Error::Unsupported(format!(
                    "wsp export: ops[{idx}] targets routed MoE experts ({}) which are outside the portable spine export allowlist",
                    item.target_label
                )));
            }
            EditOp::DampPleRows { .. } => {
                return Err(Error::Unsupported(format!(
                    "wsp export: ops[{idx}] is a PLE row overlay ({}) which cannot be exported as a low-rank adapter",
                    item.target_label
                )));
            }
        };
        if num_layers.is_some_and(|n| layer >= n) && !include_mtp {
            continue;
        }
        grouped.entry((layer, module)).or_default().push(&item.op);
    }

    let mut entries = Vec::new();
    for ((layer, module), target_ops) in grouped {
        let gain = region_scale.scale_for_layer(layer, num_layers)?;
        if gain == 0.0 {
            continue;
        }
        let (tensor_name, out_f, in_f) = headers.resolve_shape_and_name(layer, module)?;
        let mut rank = 0usize;
        let mut p_acc = Vec::new();
        let mut q_acc = Vec::new();
        let mut col_ops: Vec<&EditOp> = Vec::new();

        for &op in &target_ops {
            match op {
                EditOp::AddLowRank { cols, rank: r, u_f64, v_f64, .. } => {
                    let r = *r;
                    if r == 0 || u_f64.len() != out_f * r {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: layer{layer}.{} AddLowRank U shape mismatch",
                            module.hf_name()
                        )));
                    }
                    let p_scaled: Vec<f64> = u_f64.iter().map(|&x| x * gain).collect();
                    let q_full = match cols {
                        None => {
                            if v_f64.len() != in_f * r {
                                return Err(Error::InvalidArgument(format!(
                                    "wsp export: layer{layer}.{} AddLowRank V shape mismatch",
                                    module.hf_name()
                                )));
                            }
                            v_f64.clone()
                        }
                        Some(cs) => {
                            if v_f64.len() != cs.len() * r {
                                return Err(Error::InvalidArgument(format!(
                                    "wsp export: layer{layer}.{} AddLowRank sparse V shape mismatch",
                                    module.hf_name()
                                )));
                            }
                            let mut q = vec![0.0_f64; in_f * r];
                            for (j, &c_u32) in cs.iter().enumerate() {
                                let c = c_u32 as usize;
                                if c >= in_f {
                                    return Err(Error::InvalidArgument(format!(
                                        "wsp export: column {c} out of bounds for in_features {in_f}"
                                    )));
                                }
                                for a in 0..r {
                                    q[c * r + a] = v_f64[j * r + a];
                                }
                            }
                            q
                        }
                    };
                    append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r, &p_scaled, &q_full);
                }
                EditOp::AddRank1 { cols, u_f32, v_f32, alpha, .. } => {
                    let alpha = *alpha;
                    if alpha == 0.0 || cols.is_empty() {
                        continue;
                    }
                    if u_f32.len() != out_f || v_f32.len() != cols.len() {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: layer{layer}.{} AddRank1 dimension mismatch",
                            module.hf_name()
                        )));
                    }
                    let p_col: Vec<f64> = u_f32.iter().map(|&u| gain * f64::from(alpha) * f64::from(u)).collect();
                    let mut q_col = vec![0.0_f64; in_f];
                    for (&c, &v) in cols.iter().zip(v_f32.iter()) {
                        if c >= in_f {
                            return Err(Error::InvalidArgument(format!(
                                "wsp export: column {c} out of bounds for in_features {in_f}"
                            )));
                        }
                        q_col[c] += f64::from(v);
                    }
                    append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col);
                }
                EditOp::ProjectColumns { .. }
                | EditOp::ScaleColumns { .. }
                | EditOp::ScaleAttentionHead { .. } => col_ops.push(op),
                _ => unreachable!(),
            }
        }

        if col_ops.len() == 1
            && let EditOp::ProjectColumns { cols, dir_f32, alpha, norm_preserving: false, .. } = col_ops[0]
        {
            if *alpha != 0.0 && !cols.is_empty() {
                if dir_f32.len() != out_f {
                    return Err(Error::InvalidArgument(format!(
                        "wsp export: ProjectColumns dir_f32 len {} != out_features {out_f}",
                        dir_f32.len()
                    )));
                }
                let d_f64: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                let d_unit = normalize_f64(&d_f64)?;
                let p_col: Vec<f64> = d_unit.iter().map(|&u| -gain * f64::from(*alpha) * u).collect();
                let mut q_col = vec![0.0_f64; in_f];
                for &c in cols {
                    if c >= in_f {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: column {c} out of bounds for in_features {in_f}"
                        )));
                    }
                    let w_col = headers.read_column(&tensor_name, c)?;
                    q_col[c] += dot_f64(&d_unit, &w_col);
                }
                append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col);
            }
        } else if !col_ops.is_empty() {
            let mut touched: BTreeSet<usize> = BTreeSet::new();
            for &op in &col_ops {
                match op {
                    EditOp::ProjectColumns { cols, .. } | EditOp::ScaleColumns { cols, .. } => {
                        for &c in cols {
                            if c >= in_f {
                                return Err(Error::InvalidArgument(format!(
                                    "wsp export: column {c} out of bounds for in_features {in_f}"
                                )));
                            }
                            touched.insert(c);
                        }
                    }
                    EditOp::ScaleAttentionHead { head, .. } => {
                        let hd = headers.head_dim().ok_or_else(|| {
                            Error::InvalidArgument(
                                "wsp export: ScaleAttentionHead requires head_dim in base model config/header".into(),
                            )
                        })?;
                        let end = (head + 1) * hd;
                        if end > in_f {
                            return Err(Error::InvalidArgument(format!(
                                "wsp export: ScaleAttentionHead head {head} exceeds in_features {in_f}"
                            )));
                        }
                        for c in (head * hd)..end {
                            touched.insert(c);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let touched_cols: Vec<usize> = touched.into_iter().collect();
            let mut orig_cols: HashMap<usize, Vec<f64>> = HashMap::with_capacity(touched_cols.len());
            let mut cur_cols: HashMap<usize, Vec<f64>> = HashMap::with_capacity(touched_cols.len());
            for &c in &touched_cols {
                let col_vals = headers.read_column(&tensor_name, c)?;
                orig_cols.insert(c, col_vals.clone());
                cur_cols.insert(c, col_vals);
            }
            for &op in &col_ops {
                apply_col_op_host(op, &mut cur_cols, headers.head_dim().unwrap_or(0))?;
            }
            let r_cols = touched_cols.len();
            let mut p_cols = vec![0.0_f64; out_f * r_cols];
            let mut q_cols = vec![0.0_f64; in_f * r_cols];
            for (j, &c) in touched_cols.iter().enumerate() {
                let o = &orig_cols[&c];
                let n = &cur_cols[&c];
                for row in 0..out_f {
                    p_cols[row * r_cols + j] = gain * (n[row] - o[row]);
                }
                q_cols[c * r_cols + j] = 1.0_f64;
            }
            append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r_cols, &p_cols, &q_cols);
        }

        if rank > 0 {
            entries.push(EditBundleEntry {
                layer,
                module,
                out_features: out_f,
                in_features: in_f,
                rank,
                p_f64: p_acc,
                q_f64: q_acc,
            });
        }
    }

    Ok(entries)
}

fn apply_col_op_host(
    op: &EditOp,
    cur_cols: &mut HashMap<usize, Vec<f64>>,
    head_dim: usize,
) -> Result<()> {
    match op {
        EditOp::ScaleColumns { cols, scale, .. } => {
            let s = f64::from(*scale);
            if s != 1.0 {
                for &c in cols {
                    if let Some(v) = cur_cols.get_mut(&c) {
                        for x in v.iter_mut() {
                            *x *= s;
                        }
                    }
                }
            }
        }
        EditOp::ScaleAttentionHead { head, scale, .. } => {
            let s = f64::from(*scale);
            if s != 1.0 {
                for c in (head * head_dim)..((head + 1) * head_dim) {
                    if let Some(v) = cur_cols.get_mut(&c) {
                        for x in v.iter_mut() {
                            *x *= s;
                        }
                    }
                }
            }
        }
        EditOp::ProjectColumns { cols, dir_f32, alpha, norm_preserving, .. } => {
            let a = f64::from(*alpha);
            if a != 0.0 {
                let d_f64: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                let d_unit = normalize_f64(&d_f64)?;
                for &c in cols {
                    if let Some(v) = cur_cols.get_mut(&c) {
                        let old_norm = if *norm_preserving { norm_f64(v) } else { 0.0 };
                        let proj = a * dot_f64(&d_unit, v);
                        for (x, &u) in v.iter_mut().zip(&d_unit) {
                            *x -= proj * u;
                        }
                        if *norm_preserving {
                            let new_norm = norm_f64(v);
                            if new_norm >= DEFAULT_COLLINEARITY_FLOOR * old_norm
                                && new_norm > 0.0
                                && old_norm.is_finite()
                                && new_norm.is_finite()
                            {
                                let ratio = (old_norm / new_norm)
                                    .min(f64::from(NORM_PRESERVE_MAX_RATIO));
                                for x in v.iter_mut() {
                                    *x *= ratio;
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
