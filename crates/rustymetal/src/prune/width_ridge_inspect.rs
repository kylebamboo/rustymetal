//! Header validation (`E3.1`, `E3.2`, `E3.8`) and input/tokenizer loading for `prune width-ridge`.

use super::reap::{gguf_usize_or_first, parse_blk_prefix};
use super::safetensors_stream::StreamReader;
use super::strip_vision::{
    discover_shards_for, has_residual_multimodal_prefix, is_multimodal_skip_prefix,
    unwrap_language_model,
};
use crate::gguf::{GgmlType, Gguf, GgufLoadOptions, TensorInfo, Value};
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) const CONFIG_FILE: &str = "config.json";

#[derive(Clone, Debug)]
pub(super) struct DenseLayerFileInfo {
    pub down_dtype: Dtype,
    pub down_tensor_name: String,
    pub down_bias_dtype: Option<Dtype>,
    pub down_bias_tensor_name: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) enum ContainerKind {
    Gguf {
        arch: String,
    },
    HfDir {
        decoder_prefix: String,
        shard_names: Vec<String>,
        orig_index: Option<Json>,
        root_cfg: Json,
    },
}

#[derive(Clone, Debug)]
pub(super) struct CheckpointSpec {
    pub kind: ContainerKind,
    pub old_d_ff: usize,
    pub total_layers: usize,
    pub dense_layers: BTreeMap<usize, DenseLayerFileInfo>,
}

fn ggml_float_dtype(ty: GgmlType) -> Option<Dtype> {
    match ty {
        GgmlType::F32 => Some(Dtype::F32),
        GgmlType::F16 => Some(Dtype::F16),
        GgmlType::BF16 => Some(Dtype::BF16),
        _ => None,
    }
}

fn st_float_dtype(name: &str) -> Option<Dtype> {
    match name {
        "F32" => Some(Dtype::F32),
        "F16" => Some(Dtype::F16),
        "BF16" => Some(Dtype::BF16),
        _ => None,
    }
}

pub(super) fn parse_text_layer_tail<'a>(
    name: &'a str,
    decoder_prefix: &str,
) -> Option<(usize, &'a str)> {
    if is_multimodal_skip_prefix(name)
        || has_residual_multimodal_prefix(&unwrap_language_model(name))
    {
        return None;
    }
    let after_pfx = name.strip_prefix(decoder_prefix)?;
    let after_layers = after_pfx.strip_prefix("layers.")?;
    let (b_str, tail) = after_layers.split_once('.')?;
    let b = b_str.parse::<usize>().ok().filter(|&i| b_str == i.to_string())?;
    Some((b, tail))
}

/// Inspect `.gguf` or HF Safetensors headers (`max_buffer = 0`) to discover all dense MLP layers,
/// enforce `E3.1`, `E3.2`, and `E3.8`, and verify unquantized float dense MLP weights.
pub(super) fn inspect_checkpoint_dense_mlp(input: &Path) -> Result<CheckpointSpec> {
    let is_gguf =
        input.is_file() || input.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        inspect_gguf_dense_mlp(input)
    } else if input.is_dir() {
        inspect_hf_dense_mlp(input)
    } else {
        Err(Error::Io(format!("{}: no such GGUF file or HF directory", input.display())))
    }
}

fn inspect_gguf_dense_mlp(input: &Path) -> Result<CheckpointSpec> {
    let g = Gguf::open_with_buffer_limit(input, Device::Cpu, 0)?;
    let arch = g
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Format("width-ridge: GGUF missing general.architecture".into()))?
        .to_string();
    if arch == "deepseek41" {
        return Err(Error::Unsupported("width-ridge: DeepSeek-V4.1 models are not supported".into()));
    }
    if arch == "nemochonk" {
        return Err(Error::Unsupported("width-ridge: NemoChonk models are not supported".into()));
    }
    if arch == "gemma4"
        && (g
            .get(&format!("{arch}.embedding_length_per_layer_input"))
            .and_then(gguf_usize_or_first)
            .unwrap_or(0)
            > 0
            || g.get(&format!("{arch}.attention.shared_kv_layers"))
                .and_then(gguf_usize_or_first)
                .unwrap_or(0)
                > 0)
    {
        return Err(Error::Unsupported(
            "width-ridge: Gemma 4 PLE / shared-KV models are not supported".into(),
        ));
    }
    let ff_key = format!("{arch}.feed_forward_length");
    if matches!(g.get(&ff_key), Some(Value::Array(_)))
        && !matches!(arch.as_str(), "nemotron_h" | "nemotron_h_moe")
    {
        return Err(Error::Unsupported(format!(
            "width-ridge: {ff_key} is an array (per-layer values are not supported)"
        )));
    }
    let block_count = g
        .get(&format!("{arch}.block_count"))
        .and_then(gguf_usize_or_first)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Format(format!("width-ridge: GGUF missing {arch}.block_count")))?;
    let mtp = g
        .get(&format!("{arch}.nextn_predict_layers"))
        .and_then(gguf_usize_or_first)
        .unwrap_or(0);
    let total_layers = block_count
        .checked_sub(mtp)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            Error::Format("width-ridge: block_count must exceed nextn_predict_layers".into())
        })?;

    let mut down_by_layer: BTreeMap<usize, (&TensorInfo, Dtype)> = BTreeMap::new();
    let mut down_bias_by_layer: BTreeMap<usize, (&TensorInfo, Dtype)> = BTreeMap::new();
    let mut up_by_layer: BTreeMap<usize, &TensorInfo> = BTreeMap::new();
    let mut gate_by_layer: BTreeMap<usize, &TensorInfo> = BTreeMap::new();

    for t in g.tensors() {
        let Some((b, tail)) = parse_blk_prefix(&t.name) else {
            continue;
        };
        if b >= total_layers {
            continue;
        }
        if matches!(
            tail,
            "ffn_down.weight"
                | "ffn_up.weight"
                | "ffn_gate.weight"
                | "ffn_down.bias"
                | "ffn_up.bias"
                | "ffn_gate.bias"
        ) {
            let Some(dt) = ggml_float_dtype(t.ty) else {
                return Err(Error::Unsupported(format!(
                    "width-ridge: dense MLP tensor {:?} has quantised type {}; prune BF16/F16/F32 before quantizing",
                    t.name,
                    t.ty.name()
                )));
            };
            match tail {
                "ffn_down.weight" => {
                    if t.dims.len() != 2 {
                        return Err(Error::Format(format!("{}: expected 2-D tensor", t.name)));
                    }
                    down_by_layer.insert(b, (t, dt));
                }
                "ffn_up.weight" => {
                    if t.dims.len() != 2 {
                        return Err(Error::Format(format!("{}: expected 2-D tensor", t.name)));
                    }
                    up_by_layer.insert(b, t);
                }
                "ffn_gate.weight" => {
                    if t.dims.len() != 2 {
                        return Err(Error::Format(format!("{}: expected 2-D tensor", t.name)));
                    }
                    gate_by_layer.insert(b, t);
                }
                "ffn_down.bias" => {
                    if t.dims.len() != 1 {
                        return Err(Error::Format(format!("{}: expected 1-D tensor", t.name)));
                    }
                    down_bias_by_layer.insert(b, (t, dt));
                }
                _ => {}
            }
        }
    }

    if down_by_layer.is_empty() {
        return Err(Error::Unsupported(
            "width-ridge: model has no dense MLP layers".into(),
        ));
    }

    let mut uniform_d_ff: Option<usize> = None;
    let mut dense_layers = BTreeMap::new();
    for (&b, &(down_t, down_dt)) in &down_by_layer {
        let d_ff = down_t.dims[0];
        let d_model = down_t.dims[1];
        let up_t = up_by_layer.get(&b).ok_or_else(|| {
            Error::Format(format!("width-ridge: blk.{b} has ffn_down.weight without ffn_up.weight"))
        })?;
        if let Some(gate_t) = gate_by_layer.get(&b) {
            if gate_t.dims != [d_model, d_ff] || up_t.dims != [d_model, d_ff] {
                return Err(Error::Format(format!(
                    "width-ridge: blk.{b} gate/up dims {:?}/{:?} mismatch ffn_down {:?}",
                    gate_t.dims, up_t.dims, down_t.dims
                )));
            }
        } else if up_t.dims != [d_model, d_ff] && up_t.dims != [d_model, 2 * d_ff] {
            return Err(Error::Format(format!(
                "width-ridge: blk.{b} ffn_up.weight dims {:?} mismatch ffn_down {:?}",
                up_t.dims, down_t.dims
            )));
        }
        if let Some(first) = uniform_d_ff {
            if d_ff != first {
                return Err(Error::Unsupported(format!(
                    "width-ridge: dense MLP widths differ across layers ({first} vs {d_ff})"
                )));
            }
        } else {
            uniform_d_ff = Some(d_ff);
        }
        let (down_bias_dtype, down_bias_tensor_name) = match down_bias_by_layer.get(&b) {
            Some(&(bt, bdt)) => {
                if bt.dims != [d_model] {
                    return Err(Error::Format(format!(
                        "width-ridge: blk.{b} ffn_down.bias dims {:?} mismatch d_model {d_model}",
                        bt.dims
                    )));
                }
                (Some(bdt), Some(bt.name.clone()))
            }
            None => (None, None),
        };
        dense_layers.insert(
            b,
            DenseLayerFileInfo {
                down_dtype: down_dt,
                down_tensor_name: down_t.name.clone(),
                down_bias_dtype,
                down_bias_tensor_name,
            },
        );
    }

    Ok(CheckpointSpec {
        kind: ContainerKind::Gguf { arch },
        old_d_ff: uniform_d_ff.unwrap_or(0),
        total_layers,
        dense_layers,
    })
}

fn inspect_hf_dense_mlp(input: &Path) -> Result<CheckpointSpec> {
    let cfg_path = input.join(CONFIG_FILE);
    let cfg_bytes =
        std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root_cfg = json::parse_bytes(&cfg_bytes)?;
    let tc = root_cfg.get("text_config").unwrap_or(&root_cfg);
    let arch = tc
        .get("model_type")
        .or_else(|| root_cfg.get("model_type"))
        .and_then(Json::as_str)
        .unwrap_or("hf");
    if matches!(arch, "nemochonk" | "nemotron_shortcut")
        || matches!(root_cfg.get("model_type").and_then(Json::as_str), Some("nemochonk" | "nemotron_shortcut"))
    {
        return Err(Error::Unsupported("width-ridge: NemoChonk models are not supported".into()));
    }
    if matches!(arch, "gemma4" | "gemma4_text")
        && (tc.get("hidden_size_per_layer_input").and_then(Json::as_u64).unwrap_or(0) > 0
            || tc.get("num_kv_shared_layers").and_then(Json::as_u64).unwrap_or(0) > 0)
    {
        return Err(Error::Unsupported(
            "width-ridge: Gemma 4 PLE / shared-KV models are not supported".into(),
        ));
    }
    if tc.get("intermediate_size").is_some_and(|v| v.as_array().is_some()) {
        return Err(Error::Unsupported(format!(
            "width-ridge: {arch}.feed_forward_length is an array (per-layer values are not supported)"
        )));
    }
    let total_layers = tc
        .get("num_hidden_layers")
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Format("width-ridge: config.json missing num_hidden_layers".into()))?;

    let (orig_index, shard_names) = discover_shards_for(input, "width-ridge")?;

    let mut embed_candidates: Vec<String> = Vec::new();
    for shard_name in &shard_names {
        let reader = StreamReader::open(input.join(shard_name))?;
        for t in reader.tensors() {
            if !is_multimodal_skip_prefix(&t.name) && t.name.ends_with("embed_tokens.weight") {
                embed_candidates.push(t.name.clone());
            }
        }
    }
    let decoder_prefix = embed_candidates
        .iter()
        .min_by_key(|n| n.len())
        .map(|n| n.trim_end_matches("embed_tokens.weight").to_string())
        .unwrap_or_else(|| String::from("model."));

    let mut down_by_layer: BTreeMap<usize, (String, Dtype, Vec<usize>)> = BTreeMap::new();
    let mut down_bias_by_layer: BTreeMap<usize, (String, Dtype, Vec<usize>)> = BTreeMap::new();
    let mut up_shapes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut gate_shapes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut fused_shapes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for shard_name in &shard_names {
        let reader = StreamReader::open(input.join(shard_name))?;
        for t in reader.tensors() {
            let Some((b, tail)) = parse_text_layer_tail(&t.name, &decoder_prefix) else {
                continue;
            };
            if b >= total_layers {
                continue;
            }
            if matches!(
                tail,
                "mlp.down_proj.scales"
                    | "mlp.up_proj.scales"
                    | "mlp.gate_proj.scales"
                    | "mlp.gate_up_proj.scales"
            ) {
                return Err(Error::Unsupported(format!(
                    "width-ridge: dense MLP tensor {:?} is MLX-quantised; prune BF16/F16/F32 before quantizing",
                    t.name
                )));
            }
            if matches!(
                tail,
                "mlp.down_proj.weight"
                    | "mlp.up_proj.weight"
                    | "mlp.gate_proj.weight"
                    | "mlp.gate_up_proj.weight"
                    | "mlp.down_proj.bias"
                    | "mlp.up_proj.bias"
                    | "mlp.gate_proj.bias"
                    | "mlp.gate_up_proj.bias"
            ) {
                let Some(dt) = st_float_dtype(&t.dtype) else {
                    return Err(Error::Unsupported(format!(
                        "width-ridge: dense MLP tensor {:?} has non-float dtype {:?}; prune BF16/F16/F32 before quantizing",
                        t.name, t.dtype
                    )));
                };
                match tail {
                    "mlp.down_proj.weight" => {
                        if t.shape.len() != 2 {
                            return Err(Error::Format(format!("{}: expected 2-D tensor", t.name)));
                        }
                        down_by_layer.insert(b, (t.name.clone(), dt, t.shape.clone()));
                    }
                    "mlp.up_proj.weight" => {
                        up_shapes.insert(b, t.shape.clone());
                    }
                    "mlp.gate_proj.weight" => {
                        gate_shapes.insert(b, t.shape.clone());
                    }
                    "mlp.gate_up_proj.weight" => {
                        fused_shapes.insert(b, t.shape.clone());
                    }
                    "mlp.down_proj.bias" => {
                        if t.shape.len() != 1 {
                            return Err(Error::Format(format!("{}: expected 1-D tensor", t.name)));
                        }
                        down_bias_by_layer.insert(b, (t.name.clone(), dt, t.shape.clone()));
                    }
                    _ => {}
                }
            }
        }
    }

    if down_by_layer.is_empty() {
        return Err(Error::Unsupported(
            "width-ridge: model has no dense MLP layers".into(),
        ));
    }

    let mut uniform_d_ff: Option<usize> = None;
    let mut dense_layers = BTreeMap::new();
    for (&b, (tname, dt, down_sh)) in &down_by_layer {
        let (d_model, d_ff) = (down_sh[0], down_sh[1]);
        if let Some(fsh) = fused_shapes.get(&b) {
            if fsh.as_slice() != [2 * d_ff, d_model] {
                return Err(Error::Format(format!(
                    "width-ridge: layer {b} gate_up_proj {fsh:?} mismatch down_proj {down_sh:?}"
                )));
            }
        } else {
            let (Some(gsh), Some(ush)) = (gate_shapes.get(&b), up_shapes.get(&b)) else {
                return Err(Error::Format(format!(
                    "width-ridge: layer {b} missing gate_proj/up_proj or gate_up_proj"
                )));
            };
            if gsh.as_slice() != [d_ff, d_model] || ush.as_slice() != [d_ff, d_model] {
                return Err(Error::Format(format!(
                    "width-ridge: layer {b} gate/up {gsh:?}/{ush:?} mismatch down_proj {down_sh:?}"
                )));
            }
        }
        if let Some(first) = uniform_d_ff {
            if d_ff != first {
                return Err(Error::Unsupported(format!(
                    "width-ridge: dense MLP widths differ across layers ({first} vs {d_ff})"
                )));
            }
        } else {
            uniform_d_ff = Some(d_ff);
        }
        let (down_bias_dtype, down_bias_tensor_name) = match down_bias_by_layer.get(&b) {
            Some((bname, bdt, bsh)) => {
                if bsh.as_slice() != [d_model] {
                    return Err(Error::Format(format!(
                        "width-ridge: layer {b} mlp.down_proj.bias shape {bsh:?} mismatch d_model {d_model}"
                    )));
                }
                (Some(*bdt), Some(bname.clone()))
            }
            None => (None, None),
        };
        dense_layers.insert(
            b,
            DenseLayerFileInfo {
                down_dtype: *dt,
                down_tensor_name: tname.clone(),
                down_bias_dtype,
                down_bias_tensor_name,
            },
        );
    }

    Ok(CheckpointSpec {
        kind: ContainerKind::HfDir {
            decoder_prefix,
            shard_names,
            orig_index,
            root_cfg,
        },
        old_d_ff: uniform_d_ff.unwrap_or(0),
        total_layers,
        dense_layers,
    })
}

fn push_json_token_ids(obj: &Json, key: &str, out: &mut Vec<u32>) {
    match obj.get(key) {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(Json::as_u64)
            .filter_map(|v| u32::try_from(v).ok())
            .for_each(|id| out.push(id)),
        Some(v) => {
            if let Some(id) = v.as_u64().and_then(|x| u32::try_from(x).ok()) {
                out.push(id);
            }
        }
        None => {}
    }
}

/// Load [`LlamaModel`] (`skip_mtp: true`), [`Tokenizer`], and extra special-token exclusions.
pub(super) fn load_calib_model_and_tokenizer(
    input: &Path,
    device: Device,
) -> Result<(LlamaModel, Tokenizer, Vec<u32>)> {
    let is_gguf =
        input.is_file() || input.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        let g = Gguf::open(input, device)?;
        let mut excl = Vec::new();
        for key in [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.seperator_token_id",
            "tokenizer.ggml.separator_token_id",
        ] {
            if let Some(id) =
                g.get(key).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok())
            {
                excl.push(id);
            }
        }
        let tok = Tokenizer::from_gguf(&g)?;
        let model = g.load_model_with(GgufLoadOptions { f32_residual: false, skip_mtp: true })?;
        Ok((model, tok, excl))
    } else {
        let cfg_bytes = std::fs::read(input.join(CONFIG_FILE))
            .map_err(|e| Error::Io(format!("{}/{CONFIG_FILE}: {e}", input.display())))?;
        let root = json::parse_bytes(&cfg_bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let mut excl = Vec::new();
        for k in ["bos_token_id", "eos_token_id", "pad_token_id"] {
            push_json_token_ids(&root, k, &mut excl);
            push_json_token_ids(tc, k, &mut excl);
        }
        let tok = Tokenizer::from_file(input.join("tokenizer.json"))?;
        let model = LlamaModel::load(input, device)?;
        Ok((model, tok, excl))
    }
}
