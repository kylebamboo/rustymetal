//! Header-only weight-space pullback (`effective_dir_f64`) for `rustymetal wsp export`
//! (`docs/FP_CONTRACT_WSP.md` §10): pulls residual-stream `ProjectColumns` directions through
//! Gemma 4 post-norm + `layer_output_scale` gains and Inkling 2 short-conv gains without GPU init,
//! and fails closed (`Error::Unsupported`) when unrecognized pullback tensors are present.

use super::ops_extract::BaseModelHeaders;
use super::super::targets::EditModule;
use crate::gguf::GgmlType;
use crate::safetensors::{parse_header_from_file, read_tensor_bytes_unmapped};
use crate::wsp::ops::normalize_f64;
use crate::{Error, Result};
use reference::fp::{bf16_to_f32, f16_to_f32};
use std::fs::File;
use std::os::unix::fs::FileExt;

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
    let is_gguf = matches!(headers, BaseModelHeaders::GgufFile { .. });
    let lp = if is_gguf {
        format!("blk.{layer}")
    } else {
        format!("{}layers.{layer}", headers.decoder_prefix())
    };

    if arch == "gemma4" {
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

    if arch == "inkling2"
        || arch == "inkling2_loop"
        || headers.decoder_prefix() == "model.llm."
    {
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

    // Fail closed if an unrecognized architecture carries post-projection pullback tensors.
    let probe_suffixes = [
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
    for sfx in probe_suffixes {
        let name = format!("{lp}.{sfx}");
        if has_tensor(headers, &name) {
            return Err(Error::Unsupported(format!(
                "wsp export: layer {layer} has post-projection pullback tensor {name:?} for unsupported arch {arch:?}"
            )));
        }
    }

    normalize_f64(d_res)
}
