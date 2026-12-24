//! Header-only weight-space pullback (`effective_dir_f64`) for `rustymetal wsp export`
//! (`docs/FP_CONTRACT_WSP.md` §10): pulls residual-stream `ProjectColumns` directions through
//! Gemma 4 post-norm + `layer_output_scale` gains and Inkling 2 short-conv gains without GPU init,
//! and fails closed (`Error::Unsupported`) when unrecognized pullback tensors are present.

use super::ops_extract::BaseModelHeaders;
use super::super::targets::EditModule;
use crate::gguf::{GgmlType, Gguf, Value};
use crate::json::Json;
use crate::safetensors::{parse_header_from_file, read_tensor_bytes_unmapped};
use crate::wsp::ops::{EditOp, normalize_f64};
use crate::{Error, Result};
use reference::fp::{bf16_to_f32, f16_to_f32};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// Verified residual-stream pullback family for header-only `ProjectColumns` export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PullbackArch {
    /// Gemma 4 post-norm + optional `layer_output_scale`.
    Gemma4,
    /// Inkling 2 static post-shortconv `(1 + tap_last)`.
    Inkling2,
    /// Explicitly verified pre-norm linear-residual architectures (`llama`, `qwen2*`, `qwen3*`,
    /// `mistral*`, `glm4*`, `glm5`, `deepseek_v2/v3`).
    VerifiedLinearResidual,
    /// Unverified or unknown architecture: fails closed if ANY post-norm/scale/conv pullback
    /// tensor (including attention post-norm) is present on the target layer.
    Unknown,
}

pub(super) fn parse_attn_res_block_size_hf(j: &Json) -> Option<usize> {
    let root = j.get("text_config").unwrap_or(j);
    root.get("n_layers_per_attn_res_block")
        .or_else(|| j.get("n_layers_per_attn_res_block"))
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

pub(super) fn parse_attn_res_block_size_gguf(gguf: &Gguf, arch_str: &str) -> Option<usize> {
    gguf.get(&format!("{arch_str}.attn_res.block_size"))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

pub(super) fn is_looped_hf_checkpoint(
    j: Option<&Json>,
    weight_map: &HashMap<String, String>,
) -> bool {
    if weight_map.keys().any(|k| k.contains("loop_region_gate")) {
        return true;
    }
    let obj_has_marker = |obj: &Json| -> bool {
        obj.get("model_type")
            .and_then(Json::as_str)
            .is_some_and(|mt| matches!(mt, "glm_loop" | "glm_loop_text"))
            || obj
                .get("loop_cycles")
                .and_then(Json::as_u64)
                .is_some_and(|v| v > 1)
    };
    j.is_some_and(|j| obj_has_marker(j) || j.get("text_config").is_some_and(obj_has_marker))
}

pub(super) fn is_looped_gguf_checkpoint(gguf: &Gguf, arch_str: &str) -> bool {
    if matches!(arch_str, "glm_loop" | "glm_loop_text")
        || gguf.tensors().iter().any(|t| t.name.contains("loop_region_gate"))
    {
        return true;
    }
    gguf.get(&format!("{arch_str}.loop_cycles"))
        .and_then(Value::as_u64)
        .is_some_and(|v| v > 1)
        || gguf
            .get("glm_loop.loop_cycles")
            .and_then(Value::as_u64)
            .is_some_and(|v| v > 1)
}

/// Mirror `WeightEditSession::apply` gauge-cancellation preflight (`wsp/session.rs:285-358`) for
/// `ScaleColumns` and `ScaleAttentionHead` on post-normed Gemma 4 and Inkling 2 block-boundary `o_proj`.
pub(super) fn check_scale_gauge_cancellation(
    headers: &BaseModelHeaders,
    layer: usize,
    module: EditModule,
    in_f: usize,
    op: &EditOp,
    head_dim: Option<usize>,
) -> Result<()> {
    let pb = headers.pullback_arch();
    match op {
        EditOp::ScaleColumns { cols, scale, .. } => {
            if !scale.is_finite() {
                return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
            }
            let unique_cols: BTreeSet<usize> = cols.iter().copied().collect();
            if unique_cols.len() == in_f && *scale > 0.0 && *scale != 1.0 {
                if pb == PullbackArch::Gemma4 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm".into(),
                    ));
                }
                if pb == PullbackArch::Inkling2 && module == EditModule::AttnOut {
                    match headers.attn_res_block_size() {
                        Some(blk) if blk > 0 && layer.is_multiple_of(blk) => {
                            return Err(Error::InvalidArgument(
                                "uniform scaling across all columns on Inkling 2 block-boundary o_proj cancels in norm_depth_block".into(),
                            ));
                        }
                        None | Some(0) => {
                            return Err(Error::InvalidArgument(
                                "wsp export: Inkling 2 checkpoint missing valid attn_res_block_size for full-column o_proj ScaleColumns gauge check".into(),
                            ));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        EditOp::ScaleAttentionHead { scale, .. } => {
            if !scale.is_finite() {
                return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
            }
            if head_dim == Some(in_f) && *scale > 0.0 && *scale != 1.0 {
                if pb == PullbackArch::Gemma4 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all attention heads on post-normed Gemma 4 matrix cancels in RMSNorm".into(),
                    ));
                }
                if pb == PullbackArch::Inkling2 {
                    match headers.attn_res_block_size() {
                        Some(blk) if blk > 0 && layer.is_multiple_of(blk) => {
                            return Err(Error::InvalidArgument(
                                "uniform scaling across all attention heads on Inkling 2 block-boundary o_proj cancels in norm_depth_block".into(),
                            ));
                        }
                        None | Some(0) => {
                            return Err(Error::InvalidArgument(
                                "wsp export: Inkling 2 checkpoint missing valid attn_res_block_size for ScaleAttentionHead gauge check".into(),
                            ));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Per-layer `head_dim` layout for `ScaleAttentionHead` column selection.
#[derive(Clone, Debug)]
pub(super) enum LayerHeadDims {
    Uniform(usize),
    PerLayer(Vec<usize>),
    Missing,
    Ambiguous(String),
}

impl LayerHeadDims {
    pub(super) fn for_layer(&self, layer: usize, num_heads: Option<usize>, in_f: usize) -> Result<usize> {
        let hd = match self {
            LayerHeadDims::Uniform(d) => *d,
            LayerHeadDims::PerLayer(v) => *v.get(layer).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "wsp export: ScaleAttentionHead layer {layer} out of range for per-layer head_dim table ({} layers)",
                    v.len()
                ))
            })?,
            LayerHeadDims::Missing => {
                return Err(Error::InvalidArgument(
                    "wsp export: ScaleAttentionHead requires head_dim in base model config/header".into(),
                ));
            }
            LayerHeadDims::Ambiguous(msg) => {
                return Err(Error::InvalidArgument(format!(
                    "wsp export: ScaleAttentionHead ambiguous head_dim: {msg}"
                )));
            }
        };
        if hd == 0 {
            return Err(Error::InvalidArgument(format!(
                "wsp export: ScaleAttentionHead layer {layer} has zero head_dim"
            )));
        }
        if let Some(nh) = num_heads
            && nh.checked_mul(hd) != Some(in_f)
        {
            return Err(Error::InvalidArgument(format!(
                "wsp export: ScaleAttentionHead layer {layer} head_dim {hd} * num_heads {nh} != o_proj in_features {in_f}"
            )));
        }
        Ok(hd)
    }
}

pub(super) fn parse_layer_head_dims_hf(
    j: &Json,
    arch: PullbackArch,
    num_layers: Option<usize>,
) -> (LayerHeadDims, Option<usize>) {
    let root = j.get("text_config").unwrap_or(j);
    let int_of = |obj: &Json, k: &str| {
        obj.get(k)
            .and_then(Json::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    };
    let num_heads = int_of(root, "num_attention_heads");
    let head_dim = int_of(root, "head_dim").or_else(|| {
        let d = int_of(root, "hidden_size")?;
        let h = num_heads?;
        (h > 0).then(|| d / h)
    });
    let global_head_dim = int_of(root, "global_head_dim").or_else(|| int_of(j, "global_head_dim"));
    let swa_head_dim = int_of(root, "swa_head_dim").or_else(|| int_of(j, "swa_head_dim"));

    if arch == PullbackArch::Gemma4 {
        let Some(nl) = num_layers else {
            return (LayerHeadDims::Ambiguous("Gemma 4 config missing num_hidden_layers".into()), num_heads);
        };
        let Some(hd_swa) = head_dim else {
            return (LayerHeadDims::Missing, num_heads);
        };
        let hd_global = global_head_dim.unwrap_or(512);
        let is_swa: Vec<bool> = match root.get("layer_types").filter(|v| !v.is_null()) {
            Some(v) => {
                let Some(arr) = v.as_array() else {
                    return (LayerHeadDims::Ambiguous("Gemma 4 layer_types is not an array".into()), num_heads);
                };
                if arr.len() != nl {
                    return (
                        LayerHeadDims::Ambiguous(format!(
                            "Gemma 4 layer_types length {} != num_hidden_layers {nl}",
                            arr.len()
                        )),
                        num_heads,
                    );
                }
                let mut flags = Vec::with_capacity(nl);
                for x in arr {
                    match x.as_str() {
                        Some("sliding_attention") => flags.push(true),
                        Some("full_attention") => flags.push(false),
                        other => {
                            return (
                                LayerHeadDims::Ambiguous(format!("unsupported Gemma 4 layer_type {other:?}")),
                                num_heads,
                            );
                        }
                    }
                }
                if let Some(last) = flags.last_mut() {
                    *last = false;
                }
                flags
            }
            None => match root.get("sliding_window_pattern").filter(|v| !v.is_null()) {
                Some(v) if v.as_array().is_some() => {
                    let Some(arr) = v.as_array() else { unreachable!() };
                    if arr.len() < nl {
                        return (LayerHeadDims::Ambiguous("sliding_window_pattern shorter than num_hidden_layers".into()), num_heads);
                    }
                    let mut flags = Vec::with_capacity(nl);
                    for item in &arr[..nl] {
                        let Some(b) = item.as_bool() else {
                            return (LayerHeadDims::Ambiguous("non-bool entry in sliding_window_pattern".into()), num_heads);
                        };
                        flags.push(b);
                    }
                    flags
                }
                Some(v) => match v.as_u64().and_then(|p| usize::try_from(p).ok()) {
                    Some(p) => reference::muse::swa_pattern_from_period(nl, p),
                    None => return (LayerHeadDims::Ambiguous("invalid sliding_window_pattern".into()), num_heads),
                },
                None => {
                    let mut flags: Vec<bool> = (0..nl).map(|i| !(i + 1).is_multiple_of(6)).collect();
                    if let Some(last) = flags.last_mut() {
                        *last = false;
                    }
                    flags
                }
            },
        };
        let dims = is_swa
            .into_iter()
            .map(|swa| if swa { hd_swa } else { hd_global })
            .collect();
        return (LayerHeadDims::PerLayer(dims), num_heads);
    }

    if arch == PullbackArch::Inkling2
        && let (Some(hd), Some(hd_swa), Some(nl)) = (head_dim, swa_head_dim, num_layers)
        && hd != hd_swa
    {
        if let Some(arr) = root.get("local_layer_ids").and_then(Json::as_array) {
            let mut local = HashSet::new();
            for item in arr {
                if let Some(id) = item.as_u64().and_then(|v| usize::try_from(v).ok()) {
                    local.insert(id);
                }
            }
            let dims = (0..nl)
                .map(|i| if local.contains(&i) { hd_swa } else { hd })
                .collect();
            return (LayerHeadDims::PerLayer(dims), num_heads);
        }
        return (LayerHeadDims::Ambiguous("Inkling 2 swa_head_dim != head_dim without local_layer_ids".into()), num_heads);
    }

    if global_head_dim.is_some_and(|g| Some(g) != head_dim)
        || swa_head_dim.is_some_and(|s| Some(s) != head_dim)
    {
        return (
            LayerHeadDims::Ambiguous("multi-head-dim config without known layer schedule".into()),
            num_heads,
        );
    }

    match head_dim {
        Some(hd) => (LayerHeadDims::Uniform(hd), num_heads),
        None => (LayerHeadDims::Missing, num_heads),
    }
}

pub(super) fn parse_layer_head_dims_gguf(
    gguf: &Gguf,
    arch_str: &str,
    arch: PullbackArch,
    num_layers: Option<usize>,
) -> (LayerHeadDims, Option<usize>) {
    let u_key = |suffix: &str| {
        gguf.get(&format!("{arch_str}.{suffix}"))
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    };
    let num_heads = u_key("attention.head_count");
    let head_dim_global = u_key("attention.key_length").or_else(|| {
        let d = u_key("embedding_length")?;
        let h = num_heads?;
        (h > 0).then(|| d / h)
    });
    let head_dim_swa = u_key("attention.key_length_swa");

    if arch == PullbackArch::Gemma4 || head_dim_swa.is_some_and(|s| Some(s) != head_dim_global) {
        let Some(nl) = num_layers else {
            return (LayerHeadDims::Ambiguous("GGUF missing block_count for multi-head-dim".into()), num_heads);
        };
        let Some(hd_global) = head_dim_global else {
            return (LayerHeadDims::Missing, num_heads);
        };
        let hd_swa = head_dim_swa.unwrap_or(hd_global);
        let pat_key = format!("{arch_str}.attention.sliding_window_pattern");
        let is_swa = match gguf.get(&pat_key) {
            Some(v) if v.as_array().is_some() => match v.as_array().and_then(|a| a.as_bools()) {
                Some(bs) if bs.len() >= nl => bs[..nl].to_vec(),
                _ => return (LayerHeadDims::Ambiguous(format!("invalid {pat_key}")), num_heads),
            },
            Some(v) => match v.as_u64().and_then(|p| usize::try_from(p).ok()) {
                Some(p) => reference::muse::swa_pattern_from_period(nl, p),
                None => return (LayerHeadDims::Ambiguous(format!("invalid {pat_key}")), num_heads),
            },
            None if arch == PullbackArch::Gemma4 => reference::muse::swa_pattern_from_period(nl, 6),
            None => return (LayerHeadDims::Ambiguous("key_length_swa set without sliding_window_pattern".into()), num_heads),
        };
        let dims = is_swa
            .into_iter()
            .map(|swa| if swa { hd_swa } else { hd_global })
            .collect();
        return (LayerHeadDims::PerLayer(dims), num_heads);
    }

    match head_dim_global {
        Some(hd) => (LayerHeadDims::Uniform(hd), num_heads),
        None => (LayerHeadDims::Missing, num_heads),
    }
}

fn decode_float_bytes_f32(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Format(format!("wsp export: {name:?} F32 byte length invalid")));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Format(format!("wsp export: {name:?} BF16 byte length invalid")));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        "F16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Format(format!("wsp export: {name:?} F16 byte length invalid")));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        other => Err(Error::Unsupported(format!(
            "wsp export: pullback tensor {name:?} has unsupported dtype {other:?} (expected F32/BF16/F16)"
        ))),
    }
}

fn read_float_tensor_opt(
    headers: &BaseModelHeaders,
    name: &str,
) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
    match headers {
        BaseModelHeaders::SafetensorsDir { dir, weight_map, .. } => {
            let Some(shard) = weight_map.get(name) else {
                return Ok(None);
            };
            let shard_path = std::fs::canonicalize(dir.join(shard))
                .map_err(|e| Error::Io(format!("{}: {e}", dir.join(shard).display())))?;
            let (ds, tensors, _) = parse_header_from_file(&shard_path)?;
            let info = tensors.into_iter().find(|t| t.name == name).ok_or_else(|| {
                Error::Format(format!("wsp export: shard {shard:?} missing tensor {name:?}"))
            })?;
            let raw = read_tensor_bytes_unmapped(&shard_path, ds, &info)?;
            let vals = decode_float_bytes_f32(&info.dtype, &raw, name)?;
            Ok(Some((info.shape, vals)))
        }
        BaseModelHeaders::GgufFile { gguf, .. } => {
            if gguf.info(name).is_none() {
                return Ok(None);
            }
            let (info, shard_path, data_base) = gguf.tensor_file_offset(name)?;
            let dt_label = match info.ty {
                GgmlType::F32 => "F32",
                GgmlType::BF16 => "BF16",
                GgmlType::F16 => "F16",
                other => {
                    return Err(Error::Unsupported(format!(
                        "wsp export: GGUF pullback tensor {name:?} has unsupported type {other:?}"
                    )));
                }
            };
            let esz = if info.ty == GgmlType::F32 { 4usize } else { 2usize };
            let mut n_elems = 1usize;
            for &d in &info.dims {
                n_elems = n_elems.checked_mul(d).ok_or_else(|| {
                    Error::Format(format!("wsp export: GGUF tensor {name:?} dims overflow"))
                })?;
            }
            let n_bytes = n_elems.checked_mul(esz).ok_or_else(|| {
                Error::Format(format!("wsp export: GGUF tensor {name:?} byte length overflow"))
            })?;
            let mut raw = vec![0u8; n_bytes];
            let file = File::open(shard_path)
                .map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
            file.read_exact_at(&mut raw, data_base as u64)
                .map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
            let vals = decode_float_bytes_f32(dt_label, &raw, name)?;
            Ok(Some((info.dims.clone(), vals)))
        }
    }
}

fn read_vec_f64_req(
    headers: &BaseModelHeaders,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f64>> {
    let Some((_shape, vals)) = read_float_tensor_opt(headers, name)? else {
        return Err(Error::Unsupported(format!(
            "wsp export: missing required pullback tensor {name:?}"
        )));
    };
    if vals.len() != expected_len {
        return Err(Error::Format(format!(
            "wsp export: pullback tensor {name:?} len {} != hidden_size {expected_len}",
            vals.len()
        )));
    }
    Ok(vals.into_iter().map(f64::from).collect())
}

fn has_tensor(headers: &BaseModelHeaders, name: &str) -> bool {
    match headers {
        BaseModelHeaders::SafetensorsDir { weight_map, .. } => weight_map.contains_key(name),
        BaseModelHeaders::GgufFile { gguf, .. } => gguf.info(name).is_some(),
    }
}

/// Pull residual-stream direction `d_res` back into weight space for `(layer, module)`, matching
/// `wsp::ops::effective_dir_f64` (`docs/FP_CONTRACT_WSP.md` §10).
pub(super) fn effective_dir_f64_header_only(
    headers: &BaseModelHeaders,
    layer: usize,
    module: EditModule,
    d_res: &[f64],
) -> Result<Vec<f64>> {
    let d_model = d_res.len();
    let arch = headers.gguf_arch();
    let pb_arch = headers.pullback_arch();
    let is_gguf = matches!(headers, BaseModelHeaders::GgufFile { .. });
    let lp = if is_gguf {
        format!("blk.{layer}")
    } else {
        format!("{}layers.{layer}", headers.decoder_prefix())
    };

    if headers.has_loop_marker() {
        return Err(Error::Unsupported(format!(
            "wsp export: ProjectColumns pullback is unsupported on looped checkpoint (layer {layer}, arch {arch:?}); export precomputed AddLowRank factors instead"
        )));
    }
    if headers.has_multistream_glm() {
        return Err(Error::Unsupported(format!(
            "wsp export: ProjectColumns pullback is unsupported on multistream GLM checkpoint (layer {layer}, arch {arch:?}); export precomputed AddLowRank factors instead"
        )));
    }

    if pb_arch == PullbackArch::Gemma4 {
        if matches!(module, EditModule::SharedExpert) {
            return normalize_f64(d_res);
        }
        let gain: Vec<f64> = match module {
            EditModule::AttnOut => {
                let norm_name = if is_gguf {
                    format!("{lp}.post_attention_norm.weight")
                } else {
                    format!("{lp}.post_attention_layernorm.weight")
                };
                read_vec_f64_req(headers, &norm_name, d_model)?
            }
            EditModule::DenseMlp => {
                let ffn_name = if is_gguf {
                    format!("{lp}.post_ffw_norm.weight")
                } else {
                    format!("{lp}.post_feedforward_layernorm.weight")
                };
                let g_ffn = read_vec_f64_req(headers, &ffn_name, d_model)?;
                let norm1_name = if is_gguf {
                    format!("{lp}.post_ffw_norm_1.weight")
                } else {
                    format!("{lp}.post_feedforward_layernorm_1.weight")
                };
                let has_moe = if is_gguf {
                    has_tensor(headers, &format!("{lp}.ffn_gate_inp.weight"))
                } else {
                    has_tensor(headers, &format!("{lp}.router.proj.weight"))
                };
                if has_tensor(headers, &norm1_name) {
                    let g1 = read_vec_f64_req(headers, &norm1_name, d_model)?;
                    g_ffn.iter().zip(&g1).map(|(&a, &b)| a * b).collect()
                } else if has_moe {
                    return Err(Error::Unsupported(format!(
                        "wsp export: Gemma 4 MoE layer {layer} missing required pullback tensor {norm1_name:?}"
                    )));
                } else {
                    g_ffn
                }
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "wsp export: ProjectColumns pullback unsupported for Gemma 4 module {:?}",
                    module.hf_name()
                )));
            }
        };

        let scale_cands: Vec<String> = if is_gguf {
            vec![format!("{lp}.layer_output_scale.weight")]
        } else {
            vec![
                format!("{lp}.layer_scalar"),
                format!("{lp}.layer_output_scale.weight"),
            ]
        };
        let mut s_l = 1.0_f64;
        for cand in &scale_cands {
            if let Some((_sh, vals)) = read_float_tensor_opt(headers, cand)? {
                if vals.len() != 1 {
                    return Err(Error::Format(format!(
                        "wsp export: Gemma 4 layer {layer} {cand:?} len {} != 1",
                        vals.len()
                    )));
                }
                s_l = f64::from(vals[0]);
                break;
            }
        }
        if !s_l.is_finite() || s_l == 0.0 {
            return Err(Error::InvalidArgument(format!(
                "wsp export: Gemma 4 layer {layer} has non-finite or zero layer_output_scale ({s_l})"
            )));
        }
        let pulled: Vec<f64> = d_res.iter().zip(&gain).map(|(&d, &g)| (d * g) * s_l).collect();
        return normalize_f64(&pulled);
    }

    if pb_arch == PullbackArch::Inkling2 {
        if !matches!(module, EditModule::AttnOut) {
            return Err(Error::Unsupported(format!(
                "wsp export: ProjectColumns pullback unsupported for Inkling 2 module {:?}",
                module.hf_name()
            )));
        }
        let conv_name = if is_gguf {
            format!("{lp}.attn_post_conv.weight")
        } else {
            format!("{lp}.attn_sconv.weight")
        };
        let Some((shape, vals)) = read_float_tensor_opt(headers, &conv_name)? else {
            return Err(Error::Unsupported(format!(
                "wsp export: Inkling 2 layer {layer} missing required pullback tensor {conv_name:?}"
            )));
        };
        let k_conv = if is_gguf {
            match shape.as_slice() {
                &[k, c] if c == d_model && k >= 2 => k,
                other => {
                    return Err(Error::Format(format!(
                        "wsp export: {conv_name:?} expected GGUF dims [K>=2, {d_model}], got {other:?}"
                    )));
                }
            }
        } else {
            match shape.as_slice() {
                &[c, 1, k] | &[c, k] if c == d_model && k >= 2 => k,
                other => {
                    return Err(Error::Format(format!(
                        "wsp export: {conv_name:?} expected shape [{d_model}, (1,) K>=2], got {other:?}"
                    )));
                }
            }
        };
        let mut pulled = Vec::with_capacity(d_model);
        for (i, &d) in d_res.iter().enumerate() {
            let tap_last = f64::from(vals[i * k_conv + (k_conv - 1)]);
            pulled.push(d * (1.0_f64 + tap_last));
        }
        return normalize_f64(&pulled);
    }

    // Fail closed if any non-Gemma4/non-Inkling2 architecture carries post-projection pullback
    // tensors. Verified linear-residual pre-norm architectures (Llama/Qwen/Mistral/GLM/DeepSeek)
    // use `post_attention_layernorm` strictly as the post-residual pre-MLP norm, while unknown /
    // unverified architectures MUST also refuse attention post-norm markers.
    let ffn_and_conv_markers = [
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "post_ffw_norm.weight",
        "post_ffw_norm_1.weight",
        "layer_scalar",
        "layer_output_scale.weight",
        "attn_sconv.weight",
        "attn_post_conv.weight",
        "mlp_sconv.weight",
        "ffn_post_conv.weight",
    ];
    for sfx in ffn_and_conv_markers {
        let name = format!("{lp}.{sfx}");
        if has_tensor(headers, &name) {
            return Err(Error::Unsupported(format!(
                "wsp export: layer {layer} has post-projection pullback tensor {name:?} for unsupported arch {arch:?}"
            )));
        }
    }
    if pb_arch == PullbackArch::Unknown {
        let attn_post_norm_markers = [
            "post_attention_layernorm.weight",
            "post_attention_norm.weight",
            "post_attn_norm.weight",
            "post_norm.weight",
        ];
        for sfx in attn_post_norm_markers {
            let name = format!("{lp}.{sfx}");
            if has_tensor(headers, &name) {
                return Err(Error::Unsupported(format!(
                    "wsp export: layer {layer} has attention post-norm tensor {name:?} for unverified arch {arch:?}"
                )));
            }
        }
    }

    normalize_f64(d_res)
}
