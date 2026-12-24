//! Header-only base-model metadata inspection (`config.json` / shard headers / `Gguf::open_external_header`)
//! and exact low-rank factor extraction from `edits.json` / `session_state.json` ops (zero GPU).

use super::pullback::{
    LayerHeadDims, PullbackArch, check_scale_gauge_cancellation, effective_dir_f64_header_only,
    is_looped_gguf_checkpoint, is_looped_hf_checkpoint, parse_attn_res_block_size_gguf,
    parse_attn_res_block_size_hf, parse_layer_head_dims_gguf, parse_layer_head_dims_hf,
};
use super::super::io::{
    detect_loop_layers_from_config, discover_shards_and_map, read_config_num_layers,
};
use super::super::targets::{
    EditModule, candidate_gguf_names, candidate_weight_names, check_safe_edit_target,
};
use super::super::{EditBundleEntry, EditRegionScale};
use crate::gguf::{Gguf, Value};
use crate::json;
use crate::safetensors::parse_header_from_file;
use crate::wsp::low_rank::compute_low_rank_col;
use crate::wsp::mutate::RawColumnBits;
use crate::wsp::ops::{
    EditOp, compute_projected_col, compute_rank1_col, compute_scaled_col,
};
use crate::wsp::report::ParsedReplayOp;
use crate::wsp::verify_quant::{read_gguf_column_streaming, read_safetensors_column_streaming};
use crate::{Dtype, Error, Result};
use reference::ops::{add as f32_add, mul as f32_mul};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};

pub(super) enum BaseModelHeaders {
    SafetensorsDir {
        dir: PathBuf,
        weight_map: HashMap<String, String>,
        shapes: HashMap<String, ([usize; 2], Option<Dtype>)>,
        num_hidden_layers: Option<usize>,
        loop_layers: Option<Range<usize>>,
        head_dims: LayerHeadDims,
        num_heads: Option<usize>,
        decoder_prefix: String,
        shared_plural: bool,
        gguf_arch: String,
        pullback_arch: PullbackArch,
        has_loop_marker: bool,
        has_multistream_glm: bool,
        attn_res_block_size: Option<usize>,
    },
    GgufFile {
        path: PathBuf,
        gguf: Gguf,
        num_hidden_layers: Option<usize>,
        head_dims: LayerHeadDims,
        num_heads: Option<usize>,
        decoder_prefix: String,
        gguf_arch: String,
        pullback_arch: PullbackArch,
        has_loop_marker: bool,
        has_multistream_glm: bool,
        attn_res_block_size: Option<usize>,
    },
}

const RESIDUAL_STREAM_KEYS: [&str; 3] = ["hc_mult", "num_streams", "hyper_connection_mult"];

fn is_glm_pullback_arch(arch: &str) -> bool {
    matches!(arch, "glm4" | "glm4_moe" | "glm5")
}

fn classify_hf_model_type(
    model_type: Option<&str>,
    decoder_prefix: &str,
    has_multistream_glm: bool,
) -> (String, PullbackArch) {
    if has_multistream_glm {
        return ("glm4".into(), PullbackArch::Unknown);
    }
    if decoder_prefix == "model.llm." {
        let ga = match model_type {
            Some("inkling2_loop" | "inkling2_loop_text") => "inkling2_loop",
            _ => "inkling2",
        };
        return (ga.to_string(), PullbackArch::Inkling2);
    }
    let Some(mt) = model_type else {
        return ("llama".to_string(), PullbackArch::Unknown);
    };
    match mt {
        "qwen2" => ("qwen2".into(), PullbackArch::VerifiedLinearResidual),
        "qwen2_moe" => ("qwen2moe".into(), PullbackArch::VerifiedLinearResidual),
        "qwen3" => ("qwen3".into(), PullbackArch::VerifiedLinearResidual),
        "qwen3_moe" => ("qwen3moe".into(), PullbackArch::VerifiedLinearResidual),
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" => ("qwen35".into(), PullbackArch::VerifiedLinearResidual),
        "mistral" | "mistral3" | "llama" => ("llama".into(), PullbackArch::VerifiedLinearResidual),
        glm if is_glm_pullback_arch(glm) => ("glm4".into(), PullbackArch::VerifiedLinearResidual),
        "glm_loop" | "glm_loop_text" => ("glm_loop".into(), PullbackArch::Unknown),
        "deepseek_v2" | "deepseek_v3" => ("deepseek2".into(), PullbackArch::VerifiedLinearResidual),
        "gemma4" | "gemma4_text" => ("gemma4".into(), PullbackArch::Gemma4),
        "inkling2" | "inkling2_text" => ("inkling2".into(), PullbackArch::Inkling2),
        "inkling2_loop" | "inkling2_loop_text" => ("inkling2_loop".into(), PullbackArch::Inkling2),
        other => (other.to_string(), PullbackArch::Unknown),
    }
}

fn classify_gguf_arch(arch: Option<&str>, has_multistream_glm: bool) -> (String, PullbackArch) {
    let Some(a) = arch else {
        return ("llama".into(), PullbackArch::Unknown);
    };
    let pb = match a {
        "gemma4" => PullbackArch::Gemma4,
        "inkling2" | "inkling2_loop" => PullbackArch::Inkling2,
        glm if is_glm_pullback_arch(glm) && !has_multistream_glm => PullbackArch::VerifiedLinearResidual,
        "llama" | "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "qwen35" | "deepseek2" => {
            PullbackArch::VerifiedLinearResidual
        }
        _ => PullbackArch::Unknown,
    };
    (a.to_string(), pb)
}

pub(super) fn open_base_headers(model_path: &Path) -> Result<BaseModelHeaders> {
    if model_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let gguf = Gguf::open_external_header(model_path)?;
        let raw_arch = gguf.get("general.architecture").and_then(Value::as_str);
        let has_multistream_glm = raw_arch.filter(|arch| is_glm_pullback_arch(arch)).is_some_and(|arch| {
            RESIDUAL_STREAM_KEYS.iter().any(|key| {
                gguf.get(&format!("{arch}.{key}")).and_then(Value::as_u64).is_some_and(|n| n > 1)
            })
        });
        let (arch, pullback_arch) = classify_gguf_arch(raw_arch, has_multistream_glm);
        let has_loop_marker = is_looped_gguf_checkpoint(&gguf, &arch);
        let num_hidden_layers = gguf
            .get(&format!("{arch}.block_count"))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let (head_dims, num_heads) =
            parse_layer_head_dims_gguf(&gguf, &arch, pullback_arch, num_hidden_layers);
        let attn_res_block_size = parse_attn_res_block_size_gguf(&gguf, &arch);
        return Ok(BaseModelHeaders::GgufFile {
            path: model_path.to_path_buf(),
            gguf,
            num_hidden_layers,
            head_dims,
            num_heads,
            decoder_prefix: "model.".to_string(),
            gguf_arch: arch,
            pullback_arch,
            has_loop_marker,
            has_multistream_glm,
            attn_res_block_size,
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

    let cfg_json = std::fs::read_to_string(model_path.join("config.json"))
        .ok()
        .and_then(|raw| json::parse(&raw).ok());
    let (head_dims, num_heads, gguf_arch, pullback_arch, has_multistream_glm, attn_res_block_size) = match &cfg_json {
        Some(j) => {
            let root = j.get("text_config").unwrap_or(j);
            let mt = root.get("model_type").or_else(|| j.get("model_type")).and_then(json::Json::as_str);
            let has_multistream_glm = mt.is_some_and(is_glm_pullback_arch)
                && [root, j].iter().any(|cfg| {
                    RESIDUAL_STREAM_KEYS.iter().any(|key| {
                        cfg.get(key).and_then(json::Json::as_u64).is_some_and(|n| n > 1)
                    })
                });
            let (ga, pb) = classify_hf_model_type(mt, &decoder_prefix, has_multistream_glm);
            let (hds, nh) = parse_layer_head_dims_hf(j, pb, num_hidden_layers);
            (hds, nh, ga, pb, has_multistream_glm, parse_attn_res_block_size_hf(j))
        }
        None => {
            let (ga, pb) = classify_hf_model_type(None, &decoder_prefix, false);
            (LayerHeadDims::Missing, None, ga, pb, false, None)
        }
    };
    let has_loop_marker = is_looped_hf_checkpoint(cfg_json.as_ref(), &weight_map);

    Ok(BaseModelHeaders::SafetensorsDir {
        dir: model_path.to_path_buf(),
        weight_map,
        shapes: HashMap::new(),
        num_hidden_layers,
        loop_layers,
        head_dims,
        num_heads,
        decoder_prefix,
        shared_plural,
        gguf_arch,
        pullback_arch,
        has_loop_marker,
        has_multistream_glm,
        attn_res_block_size,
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

    pub(super) fn head_dim_for_layer(&self, layer: usize, in_f: usize) -> Result<usize> {
        match self {
            BaseModelHeaders::SafetensorsDir { head_dims, num_heads, .. }
            | BaseModelHeaders::GgufFile { head_dims, num_heads, .. } => {
                head_dims.for_layer(layer, *num_heads, in_f)
            }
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

    pub(super) fn pullback_arch(&self) -> PullbackArch {
        match self {
            BaseModelHeaders::SafetensorsDir { pullback_arch, .. }
            | BaseModelHeaders::GgufFile { pullback_arch, .. } => *pullback_arch,
        }
    }

    pub(super) fn has_loop_marker(&self) -> bool {
        match self {
            BaseModelHeaders::SafetensorsDir { has_loop_marker, .. }
            | BaseModelHeaders::GgufFile { has_loop_marker, .. } => *has_loop_marker,
        }
    }

    pub(super) fn has_multistream_glm(&self) -> bool {
        match self {
            BaseModelHeaders::SafetensorsDir { has_multistream_glm, .. }
            | BaseModelHeaders::GgufFile { has_multistream_glm, .. } => *has_multistream_glm,
        }
    }

    pub(super) fn attn_res_block_size(&self) -> Option<usize> {
        match self {
            BaseModelHeaders::SafetensorsDir { attn_res_block_size, .. }
            | BaseModelHeaders::GgufFile { attn_res_block_size, .. } => *attn_res_block_size,
        }
    }

    fn resolve_shape_and_name(
        &mut self,
        layer: usize,
        module: EditModule,
    ) -> Result<(String, usize, usize, Option<Dtype>)> {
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
                            let dt = match t.dtype.as_str() {
                                "F32" => Some(Dtype::F32),
                                "BF16" => Some(Dtype::BF16),
                                "F16" => Some(Dtype::F16),
                                _ => None,
                            };
                            shapes.insert(t.name, ([t.shape[0], t.shape[1]], dt));
                        }
                    }
                }
                let &([out_f, in_f], dt) = shapes.get(&name).ok_or_else(|| {
                    Error::Format(format!("wsp export: tensor {name:?} is not a 2-D matrix"))
                })?;
                Ok((name, out_f, in_f, dt))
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
                Ok((name, info.dims[1], info.dims[0], info.ty.dtype()))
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

fn f64_col_to_raw_bits(dt: Dtype, col: &[f64]) -> RawColumnBits {
    match dt {
        Dtype::F32 | Dtype::U32 => RawColumnBits::U32(col.iter().map(|&x| dt.store(x as f32)).collect()),
        Dtype::F16 | Dtype::BF16 => RawColumnBits::U16(col.iter().map(|&x| dt.store(x as f32) as u16).collect()),
    }
}

fn raw_bits_to_f64_col(dt: Dtype, raw: &RawColumnBits) -> Vec<f64> {
    match raw {
        RawColumnBits::U32(words) => words.iter().map(|&b| f64::from(dt.load(b))).collect(),
        RawColumnBits::U16(words) => words.iter().map(|&b| f64::from(dt.load(u32::from(b)))).collect(),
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
    headers: &BaseModelHeaders,
    layer: usize,
    module: EditModule,
    in_f: usize,
) -> Result<(BTreeSet<usize>, usize, Option<usize>)> {
    let mut touched = BTreeSet::new();
    let mut col_op_count = 0usize;
    let mut first_col_op_idx = None;
    for (idx, &op) in target_ops.iter().enumerate() {
        match op {
            EditOp::ProjectColumns { cols, .. } | EditOp::ScaleColumns { cols, .. } => {
                col_op_count += 1;
                first_col_op_idx.get_or_insert(idx);
                for &c in cols {
                    if c >= in_f {
                        return Err(Error::InvalidArgument(format!("wsp export: column {c} out of bounds for in_features {in_f}")));
                    }
                    touched.insert(c);
                }
                check_scale_gauge_cancellation(headers, layer, module, in_f, op, None)?;
            }
            EditOp::ScaleAttentionHead { head, .. } => {
                col_op_count += 1;
                first_col_op_idx.get_or_insert(idx);
                let hd = headers.head_dim_for_layer(layer, in_f)?;
                let start = head.checked_mul(hd).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                let end = head.checked_add(1).and_then(|h1| h1.checked_mul(hd)).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                if end > in_f {
                    return Err(Error::InvalidArgument(format!("wsp export: ScaleAttentionHead head {head} exceeds in_features {in_f}")));
                }
                check_scale_gauge_cancellation(headers, layer, module, in_f, op, Some(hd))?;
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
    collinearity_floor: f64,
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
        if module == EditModule::SsmOut && matches!(headers, BaseModelHeaders::GgufFile { .. }) {
            return Err(Error::Unsupported(
                "wsp export: LinearAttnOut portable export from GGUF-backed models is unsupported (on-disk ssm_out is tiled)".into(),
            ));
        }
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
        let (tensor_name, out_f, in_f, target_dtype) = headers.resolve_shape_and_name(layer, module)?;
        let (touched, col_op_count, first_col_op_idx) =
            collect_col_op_touched_cols(&target_ops, headers, layer, module, in_f)?;
        let mut rank = 0usize;
        let mut p_acc = Vec::new();
        let mut q_acc = Vec::new();

        // Rank-1 fast path ONLY when the sole op on this target is a single non-norm-preserving
        // ProjectColumns with distinct columns (no subsequent/preceding ops that would see rounded
        // intermediate column values).
        let rank1_proj_fast = target_ops.len() == 1
            && col_op_count == 1
            && first_col_op_idx == Some(0)
            && matches!(
                target_ops[0],
                EditOp::ProjectColumns { cols, norm_preserving: false, .. }
                    if cols.len() == touched.len()
            );

        // When general/mixed column ops are present, replay exact per-op typed `RawColumnBits`
        // arithmetic (`compute_low_rank_col` / `compute_rank1_col` / `compute_scaled_col` /
        // `compute_projected_col`) with intermediate target-dtype rounding and `collinearity_floor`.
        let use_col_replay = !touched.is_empty() && !rank1_proj_fast;
        let replay_dt: Option<Dtype> = if use_col_replay {
            Some(target_dtype.ok_or_else(|| {
                Error::Unsupported(format!(
                    "wsp export: mixed/typed column-op replay on quantized tensor {tensor_name:?} is not supported (requires F32/F16/BF16)"
                ))
            })?)
        } else {
            None
        };
        let touched_cols: Vec<usize> = if use_col_replay {
            touched.iter().copied().collect()
        } else {
            Vec::new()
        };
        let mut orig_cols: HashMap<usize, RawColumnBits> = HashMap::with_capacity(touched_cols.len());
        let mut cur_cols: HashMap<usize, RawColumnBits> = HashMap::with_capacity(touched_cols.len());
        if let Some(dt) = replay_dt {
            for &c in &touched_cols {
                let col_vals = headers.read_column(&tensor_name, c)?;
                let raw = f64_col_to_raw_bits(dt, &col_vals);
                orig_cols.insert(c, raw.clone());
                cur_cols.insert(c, raw);
            }
        }

        let floor_f32 = collinearity_floor as f32;
        for &op in &target_ops {
            match op {
                EditOp::AddLowRank { cols, rank: r, u_f64, v_f64, .. } => {
                    let r = *r;
                    let mut q_full = validate_and_expand_add_low_rank(
                        layer, module, out_f, in_f, cols, r, u_f64, v_f64,
                    )?;
                    if let Some(dt) = replay_dt {
                        for &c in &touched_cols {
                            let q_slice = &q_full[c * r..(c + 1) * r];
                            if q_slice.iter().any(|&x| x != 0.0)
                                && let Some(col_raw) = cur_cols.get_mut(&c)
                            {
                                *col_raw = compute_low_rank_col(dt, col_raw, u_f64, q_slice, r)?;
                            }
                            q_full[c * r..(c + 1) * r].fill(0.0);
                        }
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
                        if let (Some(dt), Some(col_raw)) = (replay_dt, cur_cols.get_mut(&c)) {
                            *col_raw = compute_rank1_col(dt, col_raw, u_f32, v, alpha);
                        } else {
                            q_col[c] += f64::from(v);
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
                EditOp::ProjectColumns { cols, dir_f32, alpha, norm_preserving, .. } => {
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
                    let u_hat_f32: Vec<f32> =
                        effective_dir_f64_header_only(headers, layer, module, &d_f64)?
                            .into_iter()
                            .map(|x| x as f32)
                            .collect();
                    if rank1_proj_fast {
                        let p_col: Vec<f64> =
                            u_hat_f32.iter().map(|&u| -gain * f64::from(*alpha) * f64::from(u)).collect();
                        let mut q_col = vec![0.0_f64; in_f];
                        for &c in cols {
                            let w_col = headers.read_column(&tensor_name, c)?;
                            let mut dot = 0.0_f32;
                            for (&u, &w) in u_hat_f32.iter().zip(&w_col) {
                                dot = f32_add(dot, f32_mul(u, w as f32));
                            }
                            q_col[c] += f64::from(dot);
                        }
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col,
                        )?;
                    } else if let Some(dt) = replay_dt {
                        for &c in cols {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_projected_col(dt, col_raw, &u_hat_f32, *alpha, *norm_preserving, floor_f32);
                            }
                        }
                    }
                }
                EditOp::ScaleColumns { cols, scale, .. } => {
                    if let Some(dt) = replay_dt {
                        for &c in cols {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_scaled_col(dt, col_raw, *scale);
                            }
                        }
                    }
                }
                EditOp::ScaleAttentionHead { head, scale, .. } => {
                    if let Some(dt) = replay_dt {
                        let hd = headers.head_dim_for_layer(layer, in_f)?;
                        let start = head.checked_mul(hd).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                        let end = head.checked_add(1).and_then(|h1| h1.checked_mul(hd)).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                        for c in start..end {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_scaled_col(dt, col_raw, *scale);
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        if let Some(dt) = replay_dt {
            let changed_cols: Vec<usize> = touched_cols.into_iter().filter(|c| orig_cols[c] != cur_cols[c]).collect();
            let r_cols = changed_cols.len();
            if r_cols > 0 {
                let p_len = out_f.checked_mul(r_cols).ok_or_else(|| Error::InvalidArgument("wsp export: P column buffer overflow".into()))?;
                let q_len = in_f.checked_mul(r_cols).ok_or_else(|| Error::InvalidArgument("wsp export: Q column buffer overflow".into()))?;
                let mut p_cols = vec![0.0_f64; p_len];
                let mut q_cols = vec![0.0_f64; q_len];
                for (j, &c) in changed_cols.iter().enumerate() {
                    let o = raw_bits_to_f64_col(dt, &orig_cols[&c]);
                    let n = raw_bits_to_f64_col(dt, &cur_cols[&c]);
                    for row in 0..out_f {
                        p_cols[row * r_cols + j] = gain * (n[row] - o[row]);
                    }
                    q_cols[c * r_cols + j] = 1.0_f64;
                }
                append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r_cols, &p_cols, &q_cols)?;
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

#[cfg(test)]
#[path = "../../tests/support/tmp_path.rs"]
mod tmp_path;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_write::GgufWriter;

    fn check_glm_pullback(path: &Path, multistream: bool, arch: &str) -> Result<()> {
        let headers = open_base_headers(path)?;
        let direction = [1.0, 0.0];
        let result = effective_dir_f64_header_only(&headers, 0, EditModule::AttnOut, &direction);
        if multistream {
            assert_eq!(headers.pullback_arch(), PullbackArch::Unknown);
            assert!(matches!(result, Err(Error::Unsupported(ref msg)) if *msg == format!(
                "wsp export: ProjectColumns pullback is unsupported on multistream GLM checkpoint (layer 0, arch {arch:?}); export precomputed AddLowRank factors instead"
            )), "{result:?}");
        } else {
            assert_eq!(headers.pullback_arch(), PullbackArch::VerifiedLinearResidual);
            assert_eq!(result?, direction);
        }
        Ok(())
    }

    #[test]
    fn glm_multistream_hf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tmp_path::TmpPath::dir("wsp-glm-pullback", "hf");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.self_attn.o_proj.weight":"model.safetensors"}}"#,
        )?;
        for (cfg, multistream) in [
            (r#"{"model_type":"glm5","hc_mult":4}"#, true),
            (r#"{"model_type":"glm5","hc_mult":1}"#, false),
            (r#"{"model_type":"glm5"}"#, false),
            (r#"{"text_config":{"model_type":"glm4","num_streams":4}}"#, true),
            (r#"{"hyper_connection_mult":4,"text_config":{"model_type":"glm4_moe","hyper_connection_mult":1}}"#, true),
        ] {
            std::fs::write(dir.join("config.json"), cfg)?;
            check_glm_pullback(&dir, multistream, "glm4")?;
        }
        Ok(())
    }

    #[test]
    fn glm_multistream_gguf_headers_refuse_project_columns_pullback() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = tmp_path::TmpPath::new("wsp-glm-pullback", "base.gguf");
        for (arch, counts, multistream) in [
            ("glm5", &[("hc_mult", 4)][..], true),
            ("glm5", &[("hc_mult", 1)][..], false),
            ("glm4", &[][..], false),
            ("glm4", &[("num_streams", 4)][..], true),
            ("glm4_moe", &[("hc_mult", 1), ("hyper_connection_mult", 4)][..], true),
        ] {
            let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
            metadata.extend(counts.iter().map(|&(key, count)| (format!("{arch}.{key}"), Value::U32(count))));
            GgufWriter::new(std::fs::File::create(&path)?, &metadata, Vec::new())?.finish()?;
            check_glm_pullback(&path, multistream, arch)?;
        }
        Ok(())
    }
}
