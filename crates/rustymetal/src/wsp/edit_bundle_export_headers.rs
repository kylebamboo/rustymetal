//! Header-only inspection of base-model GGUF files and safetensors directories.

use super::super::io::{
    detect_loop_layers_from_config, discover_shards_and_map, read_config_num_layers,
};
use super::super::targets::{EditModule, candidate_gguf_names, candidate_weight_names};
use super::pullback::{
    LayerHeadDims, PullbackArch, is_looped_gguf_checkpoint, is_looped_hf_checkpoint,
    parse_attn_res_block_size_gguf, parse_attn_res_block_size_hf, parse_layer_head_dims_gguf,
    parse_layer_head_dims_hf,
};
use crate::gguf::{Gguf, Value};
use crate::json;
use crate::safetensors::parse_header_from_file;
use crate::wsp::verify_quant::{read_gguf_column_streaming, read_safetensors_column_streaming};
use crate::{Dtype, Error, Result};
use std::collections::HashMap;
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

const RESIDUAL_STREAM_KEYS: [&str; 4] = ["hc_mult", "num_streams", "hyper_connection_mult", "mhc.stream_count"];

fn is_glm_pullback_arch(arch: &str) -> bool {
    matches!(arch, "glm4" | "glm4_moe" | "glm5")
}

fn has_multistream_glm_metadata(arch: &str, counts: impl Iterator<Item = u64>) -> bool {
    let default_count = match arch {
        "glm5next" | "glm5-next" => 4,
        "glm4" | "glm4_moe" | "glm4_moe_lite" | "glm5" | "glm_moe_dsa" => 1,
        _ => return false,
    };
    counts.max().unwrap_or(default_count) > 1
}

fn is_mhc_layer_tensor(name: &str, layer_prefix: &str) -> bool {
    let Some((layer, tensor)) = name.strip_prefix(layer_prefix).and_then(|s| s.split_once('.')) else {
        return false;
    };
    layer.parse::<usize>().is_ok()
        && matches!(
            tensor,
            "attn_mhc_proj.weight" | "attn_mhc_pre.bias" | "attn_mhc_post.bias" | "attn_mhc_res.bias"
                | "ffn_mhc_proj.weight" | "ffn_mhc_pre.bias" | "ffn_mhc_post.bias" | "ffn_mhc_res.bias"
                | "mhc.b_res" | "mhc.h_res"
        )
}

fn classify_hf_model_type(
    model_type: Option<&str>,
    decoder_prefix: &str,
    has_multistream_glm: bool,
) -> (String, PullbackArch) {
    if let Some(mt @ ("glm5next" | "glm5-next" | "glm_moe_dsa" | "glm4_moe_lite")) = model_type {
        return (mt.into(), PullbackArch::Unknown);
    }
    if has_multistream_glm && model_type.is_some_and(is_glm_pullback_arch) {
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
        let has_multistream_glm = raw_arch.is_some_and(|arch| {
            let counts = RESIDUAL_STREAM_KEYS.into_iter().filter_map(|key| {
                gguf.get(&format!("{arch}.{key}")).and_then(Value::as_u64)
            });
            has_multistream_glm_metadata(arch, counts)
        }) || gguf.tensors().iter().any(|t| is_mhc_layer_tensor(&t.name, "blk."));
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
    let layer_prefix = format!("{decoder_prefix}layers.");
    let has_mhc_tensors = weight_map.keys().any(|name| is_mhc_layer_tensor(name, &layer_prefix));
    let (head_dims, num_heads, gguf_arch, pullback_arch, has_multistream_glm, attn_res_block_size) = match &cfg_json {
        Some(j) => {
            let root = j.get("text_config").unwrap_or(j);
            let mt = root.get("model_type").or_else(|| j.get("model_type")).and_then(json::Json::as_str);
            let has_multistream_glm = has_mhc_tensors || mt.is_some_and(|arch| {
                let counts = [root, j].into_iter().flat_map(|cfg| {
                    RESIDUAL_STREAM_KEYS.into_iter().chain(["mhc_stream_count"])
                        .filter_map(|key| cfg.get(key).and_then(json::Json::as_u64))
                });
                has_multistream_glm_metadata(arch, counts)
            });
            let (ga, pb) = classify_hf_model_type(mt, &decoder_prefix, has_multistream_glm);
            let (hds, nh) = parse_layer_head_dims_hf(j, pb, num_hidden_layers);
            (hds, nh, ga, pb, has_multistream_glm, parse_attn_res_block_size_hf(j))
        }
        None => {
            let (ga, pb) = classify_hf_model_type(None, &decoder_prefix, false);
            (LayerHeadDims::Missing, None, ga, pb, has_mhc_tensors, None)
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

    pub(super) fn resolve_shape_and_name(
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

    pub(super) fn read_column(&self, tensor_name: &str, col: usize) -> Result<Vec<f64>> {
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
