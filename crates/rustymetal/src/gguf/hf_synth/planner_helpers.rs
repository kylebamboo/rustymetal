//! Focused tensor-naming, geometry validation, and legacy split-expert pre-validation helpers
//! for [`super::planner`].

use super::planner::{MoeExportLayout, scale_len_err};
use crate::gguf::{Arch, GgmlType, Header, TensorInfo};
use crate::{Error, Result};
use std::collections::BTreeMap;

pub(super) fn parse_blk_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok().filter(|&i| l_str == i.to_string())?;
    Some((layer, tail))
}

pub(super) fn header_info<'a>(header: &'a Header, name: &str) -> Option<&'a TensorInfo> {
    header.tensors.iter().find(|t| t.name == name)
}

pub(super) fn is_gemma4_model_owned_scale(arch: Arch, name: &str) -> bool {
    arch == Arch::Gemma4
        && parse_blk_tensor(name)
            .is_some_and(|(_, tail)| matches!(tail, "ffn_gate_inp.scale" | "ffn_down_exps.scale"))
}

pub(super) fn is_nvfp4_companion_scale(arch: Arch, header: &Header, name: &str) -> bool {
    if is_gemma4_model_owned_scale(arch, name) {
        return false;
    }
    let Some(base) = crate::gguf::nvfp4_scale_base(name) else {
        return false;
    };
    header_info(header, &format!("{base}.weight")).is_some_and(|t| t.ty == GgmlType::NVFP4)
}

pub(super) fn validate_nvfp4_scale_header(
    header: &Header,
    weight_name: &str,
    lead: usize,
    rows: usize,
) -> Result<String> {
    let base = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let scale_name = format!("{base}.scale");
    let Some(st) = header_info(header, &scale_name) else {
        return Err(scale_len_err(&scale_name, 0, lead, rows));
    };
    let n = if st.dims.is_empty() {
        0
    } else {
        st.dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Format(format!("gguf hf-synth: NVFP4 scale {scale_name:?} shape overflows"))
            })?
    };
    if st.ty != GgmlType::F32 || n == 0 || !(n == 1 || n == lead || n == rows) {
        return Err(scale_len_err(&scale_name, n, lead, rows));
    }
    Ok(scale_name)
}

pub(super) fn validate_tensor_row_layout(t: &TensorInfo, rows: usize, row_bytes: usize) -> Result<()> {
    let Some(&inner) = t.dims.first() else {
        return Err(Error::Format(format!("gguf hf-synth: tensor {:?} has empty dims", t.name)));
    };
    let bs = t.ty.block_size();
    if bs == 0 || !inner.is_multiple_of(bs) {
        return Err(Error::Format(format!(
            "gguf hf-synth: tensor {:?} inner dim {inner} is not a multiple of {} block size {bs}",
            t.name,
            t.ty.name()
        )));
    }
    if rows.checked_mul(row_bytes) != Some(t.nbytes) {
        return Err(Error::Format(format!(
            "gguf hf-synth: tensor {:?} byte size {} does not match {rows}x{row_bytes}",
            t.name, t.nbytes
        )));
    }
    Ok(())
}

pub(super) fn tensor_rows_and_row_bytes(t: &TensorInfo) -> Result<(usize, usize)> {
    let shape = t.shape();
    if shape.is_empty() {
        return Err(Error::Format(format!("gguf hf-synth: tensor {:?} has empty dims", t.name)));
    }
    let (rows, row_bytes) = if shape.len() == 1 {
        if t.ty.block_size() == 1 {
            (shape[0], t.ty.type_size())
        } else {
            (1, t.row_bytes())
        }
    } else {
        let rows = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Format(format!("gguf hf-synth: tensor {:?} row count overflows", t.name))
            })?;
        (rows, t.row_bytes())
    };
    validate_tensor_row_layout(t, rows, row_bytes)?;
    Ok((rows, row_bytes))
}

pub(super) fn parse_legacy_split_expert(
    name: &str,
    layers: usize,
) -> Option<(usize, &'static str, &'static str, usize)> {
    let (layer, tail) = parse_blk_tensor(name)?;
    if layer >= layers {
        return None;
    }
    let (part, rest) = tail.split_once('.')?;
    let (gg_part, proj) = match part {
        "ffn_gate" => ("ffn_gate", "gate_proj"),
        "ffn_up" => ("ffn_up", "up_proj"),
        "ffn_down" => ("ffn_down", "down_proj"),
        _ => return None,
    };
    let (e_str, suffix) = rest.split_once('.')?;
    if suffix != "weight" {
        return None;
    }
    let e = e_str.parse::<usize>().ok().filter(|&idx| e_str == idx.to_string())?;
    Some((layer, gg_part, proj, e))
}

/// Pre-validate all legacy split per-expert GGUF tensors (`blk.{i}.ffn_{gate,up,down}.{e}.weight`).
///
/// Mirrors `gguf/moe.rs:206-279`: enforces `ex < expert_count`, forbids packed+split mixing,
/// checks uniform 2-D shape & dtype across complete `0..expert_count` groups, and refuses
/// `MoeExportLayout::StackedSwitchMlp` instead of emitting duplicate 2-D `hf_name` entries.
pub(super) fn validate_legacy_split_experts(
    header: &Header,
    layers: usize,
    expert_count: usize,
    layout: MoeExportLayout,
) -> Result<()> {
    let mut groups: BTreeMap<(usize, &'static str), Vec<(usize, &TensorInfo)>> = BTreeMap::new();
    for t in &header.tensors {
        let Some((layer, gg_part, _proj, ex)) = parse_legacy_split_expert(&t.name, layers) else {
            continue;
        };
        if layout == MoeExportLayout::StackedSwitchMlp {
            return Err(Error::Unsupported(format!(
                "gguf hf-synth: legacy split expert tensor {:?} cannot be exported as StackedSwitchMlp (use SplitPerExpert)",
                t.name
            )));
        }
        if expert_count == 0 || ex >= expert_count {
            return Err(Error::Format(format!(
                "gguf hf-synth: legacy split expert tensor {:?} has index {ex} >= expert_count {expert_count}",
                t.name
            )));
        }
        let shape = t.shape();
        if shape.len() != 2 {
            return Err(Error::Format(format!(
                "gguf hf-synth: expected 2-D split expert tensor for {:?}, got {shape:?}",
                t.name
            )));
        }
        groups.entry((layer, gg_part)).or_default().push((ex, t));
    }

    for ((layer, gg_part), mut members) in groups {
        let packed = format!("blk.{layer}.{gg_part}_exps.weight");
        if header_info(header, &packed).is_some() {
            return Err(Error::Format(format!(
                "gguf hf-synth: layer {layer} mixes packed {gg_part}_exps and split {gg_part}.N.weight"
            )));
        }
        members.sort_by_key(|(ex, _)| *ex);
        if members.len() != expert_count
            || members.iter().enumerate().any(|(idx, (ex, _))| *ex != idx)
        {
            return Err(Error::Format(format!(
                "gguf hf-synth: layer {layer} {gg_part} split experts must cover 0..{expert_count} without gaps or duplicates (got {} entries)",
                members.len()
            )));
        }
        let (_, t0) = members[0];
        let s0 = t0.shape();
        for &(_, te) in &members[1..] {
            if te.ty != t0.ty || te.shape() != s0 {
                return Err(Error::Format(format!(
                    "gguf hf-synth: split expert {:?} has {:?} {}, expected {s0:?} {}",
                    te.name,
                    te.shape(),
                    te.ty.name(),
                    t0.ty.name()
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn mixtral_proj_name(proj: &str) -> &'static str {
    match proj {
        "gate_proj" => "w1",
        "up_proj" => "w3",
        _ => "w2",
    }
}

pub(super) fn map_extra_hf_name(arch: Arch, name: &str, layers: usize) -> Option<String> {
    if arch.is_lfm2() {
        if name == "token_embd_norm.weight" {
            return Some("model.embedding_norm.weight".into());
        }
        if let Some((i, tail)) = parse_blk_tensor(name)
            && i < layers
        {
            return match tail {
                "shortconv.conv.weight" => Some(format!("model.layers.{i}.conv.conv.weight")),
                "shortconv.in_proj.weight" => Some(format!("model.layers.{i}.conv.in_proj.weight")),
                "shortconv.out_proj.weight" => Some(format!("model.layers.{i}.conv.out_proj.weight")),
                "ffn_gate_inp.weight" => Some(format!("model.layers.{i}.feed_forward.gate.weight")),
                "exp_probs_b.bias" => Some(format!("model.layers.{i}.feed_forward.expert_bias")),
                _ => None,
            };
        }
    }
    if arch == Arch::DeepSeek2
        && let Some((i, tail)) = parse_blk_tensor(name)
        && i < layers
    {
        return match tail {
            "attn_q_a.weight" => Some(format!("model.layers.{i}.self_attn.q_a_proj.weight")),
            "attn_q_a_norm.weight" => Some(format!("model.layers.{i}.self_attn.q_a_layernorm.weight")),
            "attn_q_b.weight" => Some(format!("model.layers.{i}.self_attn.q_b_proj.weight")),
            "attn_kv_a_mqa.weight" => Some(format!("model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight")),
            "attn_kv_a_norm.weight" => Some(format!("model.layers.{i}.self_attn.kv_a_layernorm.weight")),
            "attn_kv_b.weight" => Some(format!("model.layers.{i}.self_attn.kv_b_proj.weight")),
            "attn_k_b.weight" => Some(format!("model.layers.{i}.self_attn.k_b_proj.weight")),
            "attn_v_b.weight" => Some(format!("model.layers.{i}.self_attn.v_b_proj.weight")),
            "ffn_gate_inp.weight" => Some(format!("model.layers.{i}.mlp.gate.weight")),
            "exp_probs_b.bias" => Some(format!("model.layers.{i}.mlp.gate.e_score_correction_bias")),
            "ffn_gate_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.gate_proj.weight")),
            "ffn_up_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.up_proj.weight")),
            "ffn_down_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.down_proj.weight")),
            _ => None,
        };
    }
    if arch == Arch::Gemma4 {
        match name {
            "per_layer_token_embd.weight" => return Some("model.embed_tokens_per_layer.weight".into()),
            "per_layer_model_proj.weight" => return Some("model.per_layer_model_projection.weight".into()),
            "per_layer_proj_norm.weight" => return Some("model.per_layer_projection_norm.weight".into()),
            _ => {}
        }
        if let Some((i, tail)) = parse_blk_tensor(name)
            && i < layers
        {
            return match tail {
                "post_attention_norm.weight" => Some(format!("model.layers.{i}.post_attention_layernorm.weight")),
                "ffn_norm.weight" => Some(format!("model.layers.{i}.pre_feedforward_layernorm.weight")),
                "post_ffw_norm.weight" => Some(format!("model.layers.{i}.post_feedforward_layernorm.weight")),
                "layer_output_scale.weight" => Some(format!("model.layers.{i}.layer_scalar")),
                "inp_gate.weight" => Some(format!("model.layers.{i}.per_layer_input_gate.weight")),
                "proj.weight" => Some(format!("model.layers.{i}.per_layer_projection.weight")),
                "post_norm.weight" => Some(format!("model.layers.{i}.post_per_layer_input_norm.weight")),
                "ffn_gate_inp.weight" => Some(format!("model.layers.{i}.router.proj.weight")),
                "ffn_gate_inp.scale" => Some(format!("model.layers.{i}.router.scale")),
                "ffn_down_exps.scale" => Some(format!("model.layers.{i}.router.per_expert_scale")),
                "pre_ffw_norm_2.weight" => Some(format!("model.layers.{i}.pre_feedforward_layernorm_2.weight")),
                "post_ffw_norm_1.weight" => Some(format!("model.layers.{i}.post_feedforward_layernorm_1.weight")),
                "post_ffw_norm_2.weight" => Some(format!("model.layers.{i}.post_feedforward_layernorm_2.weight")),
                _ => None,
            };
        }
    }
    None
}
