//! Header-only base-model metadata inspection (`config.json` / shard headers / `Gguf::open_external_header`)
//! and exact low-rank factor extraction from `edits.json` / `session_state.json` ops (zero GPU).

use super::pullback::effective_dir_f64_header_only;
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
use crate::wsp::ops::{EditOp, NORM_PRESERVE_MAX_RATIO, dot_f64, norm_f64};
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
        "inkling2" | "inkling2_text" => "inkling2",
        "inkling2_loop" | "inkling2_loop_text" => "inkling2_loop",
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
    } else if weight_map.keys().any(|k| k.starts_with("model.llm.layers.")) {
        "model.llm.".to_string()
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
) -> Result<()> {
    let old_r = *acc_rank;
    let new_r = old_r
        .checked_add(add_rank)
        .ok_or_else(|| Error::InvalidArgument("wsp export: combined rank overflow".into()))?;
    let p_len = out_f
        .checked_mul(new_r)
        .ok_or_else(|| Error::InvalidArgument("wsp export: P buffer size overflow".into()))?;
    let q_len = in_f
        .checked_mul(new_r)
        .ok_or_else(|| Error::InvalidArgument("wsp export: Q buffer size overflow".into()))?;
    let mut next_p = vec![0.0_f64; p_len];
    for row in 0..out_f {
        for a in 0..old_r {
            next_p[row * new_r + a] = acc_p[row * old_r + a];
        }
        for a in 0..add_rank {
            next_p[row * new_r + old_r + a] = add_p[row * add_rank + a];
        }
    }
    let mut next_q = vec![0.0_f64; q_len];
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
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_and_expand_add_low_rank(
    layer: usize,
    module: EditModule,
    out_f: usize,
    in_f: usize,
    cols: &Option<Vec<u32>>,
    r: usize,
    u_f64: &[f64],
    v_f64: &[f64],
) -> Result<Vec<f64>> {
    if r == 0 || out_f.checked_mul(r) != Some(u_f64.len()) {
        return Err(Error::InvalidArgument(format!(
            "wsp export: layer{layer}.{} AddLowRank U shape mismatch",
            module.hf_name()
        )));
    }
    match cols {
        None => {
            if in_f.checked_mul(r) != Some(v_f64.len()) {
                return Err(Error::InvalidArgument(format!(
                    "wsp export: layer{layer}.{} AddLowRank V shape mismatch",
                    module.hf_name()
                )));
            }
            Ok(v_f64.to_vec())
        }
        Some(cs) => {
            if cs.len().checked_mul(r) != Some(v_f64.len()) {
                return Err(Error::InvalidArgument(format!(
                    "wsp export: layer{layer}.{} AddLowRank sparse V shape mismatch",
                    module.hf_name()
                )));
            }
            let q_len = in_f
                .checked_mul(r)
                .ok_or_else(|| Error::InvalidArgument("wsp export: Q buffer size overflow".into()))?;
            let mut q = vec![0.0_f64; q_len];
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
            Ok(q)
        }
    }
}

fn collect_col_op_touched_cols(
    target_ops: &[&EditOp],
    in_f: usize,
    head_dim: Option<usize>,
) -> Result<(BTreeSet<usize>, usize, Option<usize>)> {
    let mut touched = BTreeSet::new();
    let mut col_op_count = 0usize;
    let mut first_col_op_idx = None;
    for (idx, &op) in target_ops.iter().enumerate() {
        match op {
            EditOp::ProjectColumns { cols, .. } | EditOp::ScaleColumns { cols, .. } => {
                col_op_count += 1;
                if first_col_op_idx.is_none() {
                    first_col_op_idx = Some(idx);
                }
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
                col_op_count += 1;
                if first_col_op_idx.is_none() {
                    first_col_op_idx = Some(idx);
                }
                let hd = head_dim.ok_or_else(|| {
                    Error::InvalidArgument(
                        "wsp export: ScaleAttentionHead requires head_dim in base model config/header".into(),
                    )
                })?;
                let start = head
                    .checked_mul(hd)
                    .ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                let end = head
                    .checked_add(1)
                    .and_then(|h1| h1.checked_mul(hd))
                    .ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                if end > in_f {
                    return Err(Error::InvalidArgument(format!(
                        "wsp export: ScaleAttentionHead head {head} exceeds in_features {in_f}"
                    )));
                }
                for c in start..end {
                    touched.insert(c);
                }
            }
            _ => {}
        }
    }
    Ok((touched, col_op_count, first_col_op_idx))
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
        let (touched, col_op_count, first_col_op_idx) =
            collect_col_op_touched_cols(&target_ops, in_f, headers.head_dim())?;
        let mut rank = 0usize;
        let mut p_acc = Vec::new();
        let mut q_acc = Vec::new();

        // Rank-1 fast path ONLY when a single non-norm-preserving ProjectColumns has no preceding
        // ops and no duplicate columns (so it operates strictly on base W_0).
        let rank1_proj_fast = col_op_count == 1
            && first_col_op_idx == Some(0)
            && matches!(
                target_ops[0],
                EditOp::ProjectColumns { cols, norm_preserving: false, .. }
                    if cols.len() == touched.len()
            );

        // When general column ops are present, fold all ops touching `touched` into `cur_cols`
        // in exact source order, and emit additive ops ONLY on columns outside `touched`.
        let use_col_replay = !touched.is_empty() && !rank1_proj_fast;
        let touched_cols: Vec<usize> = if use_col_replay {
            touched.iter().copied().collect()
        } else {
            Vec::new()
        };
        let mut orig_cols: HashMap<usize, Vec<f64>> = HashMap::with_capacity(touched_cols.len());
        let mut cur_cols: HashMap<usize, Vec<f64>> = HashMap::with_capacity(touched_cols.len());
        for &c in &touched_cols {
            let col_vals = headers.read_column(&tensor_name, c)?;
            orig_cols.insert(c, col_vals.clone());
            cur_cols.insert(c, col_vals);
        }

        let hd = headers.head_dim().unwrap_or(0);
        for &op in &target_ops {
            match op {
                EditOp::AddLowRank { cols, rank: r, u_f64, v_f64, .. } => {
                    let r = *r;
                    let mut q_full = validate_and_expand_add_low_rank(
                        layer, module, out_f, in_f, cols, r, u_f64, v_f64,
                    )?;
                    for &c in &touched_cols {
                        let q_slice = &q_full[c * r..(c + 1) * r];
                        if q_slice.iter().any(|&x| x != 0.0)
                            && let Some(col_vec) = cur_cols.get_mut(&c)
                        {
                            for (row, dst) in col_vec.iter_mut().enumerate() {
                                let mut delta = 0.0_f64;
                                for a in 0..r {
                                    delta += u_f64[row * r + a] * q_slice[a];
                                }
                                *dst += delta;
                            }
                        }
                        q_full[c * r..(c + 1) * r].fill(0.0);
                    }
                    if !use_col_replay || q_full.iter().any(|&x| x != 0.0) {
                        let p_scaled: Vec<f64> = u_f64.iter().map(|&x| x * gain).collect();
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r, &p_scaled, &q_full,
                        )?;
                    }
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
                    let mut q_col = vec![0.0_f64; in_f];
                    let a_f64 = f64::from(alpha);
                    for (&c, &v) in cols.iter().zip(v_f32.iter()) {
                        if c >= in_f {
                            return Err(Error::InvalidArgument(format!(
                                "wsp export: column {c} out of bounds for in_features {in_f}"
                            )));
                        }
                        let vf = f64::from(v);
                        if let Some(col_vec) = cur_cols.get_mut(&c) {
                            let av = a_f64 * vf;
                            for (dst, &u) in col_vec.iter_mut().zip(u_f32.iter()) {
                                *dst += av * f64::from(u);
                            }
                        } else {
                            q_col[c] += vf;
                        }
                    }
                    if !use_col_replay || q_col.iter().any(|&x| x != 0.0) {
                        let p_col: Vec<f64> =
                            u_f32.iter().map(|&u| gain * a_f64 * f64::from(u)).collect();
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col,
                        )?;
                    }
                }
                EditOp::ProjectColumns { cols, dir_f32, alpha, .. } => {
                    if dir_f32.len() != out_f {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: ProjectColumns dir_f32 len {} != out_features {out_f}",
                            dir_f32.len()
                        )));
                    }
                    if *alpha == 0.0 || cols.is_empty() {
                        continue;
                    }
                    let d_f64: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                    let d_unit = effective_dir_f64_header_only(headers, layer, module, &d_f64)?;
                    if rank1_proj_fast {
                        let p_col: Vec<f64> =
                            d_unit.iter().map(|&u| -gain * f64::from(*alpha) * u).collect();
                        let mut q_col = vec![0.0_f64; in_f];
                        for &c in cols {
                            let w_col = headers.read_column(&tensor_name, c)?;
                            q_col[c] += dot_f64(&d_unit, &w_col);
                        }
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col,
                        )?;
                    } else {
                        apply_col_op_host(op, &mut cur_cols, hd, Some(&d_unit))?;
                    }
                }
                EditOp::ScaleColumns { .. } | EditOp::ScaleAttentionHead { .. } => {
                    apply_col_op_host(op, &mut cur_cols, hd, None)?;
                }
                _ => unreachable!(),
            }
        }

        if use_col_replay {
            let changed_cols: Vec<usize> = touched_cols
                .into_iter()
                .filter(|c| orig_cols[c] != cur_cols[c])
                .collect();
            let r_cols = changed_cols.len();
            if r_cols > 0 {
                let p_len = out_f
                    .checked_mul(r_cols)
                    .ok_or_else(|| Error::InvalidArgument("wsp export: P column buffer overflow".into()))?;
                let q_len = in_f
                    .checked_mul(r_cols)
                    .ok_or_else(|| Error::InvalidArgument("wsp export: Q column buffer overflow".into()))?;
                let mut p_cols = vec![0.0_f64; p_len];
                let mut q_cols = vec![0.0_f64; q_len];
                for (j, &c) in changed_cols.iter().enumerate() {
                    let o = &orig_cols[&c];
                    let n = &cur_cols[&c];
                    for row in 0..out_f {
                        p_cols[row * r_cols + j] = gain * (n[row] - o[row]);
                    }
                    q_cols[c * r_cols + j] = 1.0_f64;
                }
                append_factor_pair(
                    out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r_cols, &p_cols, &q_cols,
                )?;
            }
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
    pulled_dir: Option<&[f64]>,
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
                let start = head
                    .checked_mul(head_dim)
                    .ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                let end = head
                    .checked_add(1)
                    .and_then(|h1| h1.checked_mul(head_dim))
                    .ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                for c in start..end {
                    if let Some(v) = cur_cols.get_mut(&c) {
                        for x in v.iter_mut() {
                            *x *= s;
                        }
                    }
                }
            }
        }
        EditOp::ProjectColumns { cols, alpha, norm_preserving, .. } => {
            let a = f64::from(*alpha);
            if a != 0.0 {
                let d_unit = pulled_dir.ok_or_else(|| {
                    Error::Internal("wsp export: missing pulled-back direction for ProjectColumns".into())
                })?;
                for &c in cols {
                    if let Some(v) = cur_cols.get_mut(&c) {
                        let old_norm = if *norm_preserving { norm_f64(v) } else { 0.0 };
                        let proj = a * dot_f64(d_unit, v);
                        for (x, &u) in v.iter_mut().zip(d_unit) {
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
