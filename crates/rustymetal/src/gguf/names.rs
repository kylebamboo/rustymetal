//! GGUF-to-HuggingFace tensor name mapping and Llama Q/K row un-permutation.

use super::config::{Arch, ModelConfig, RopeScaling};
use crate::{Array, Error, Result};

const YARN_DEFAULT_CONTEXT: u64 = 4096;

/// Resolve GGUF YaRN RoPE scaling metadata into [`crate::rope::Scaling`].
pub(super) fn resolve_rope_scaling(arch: Arch, rs: &RopeScaling, context_length: Option<u64>) -> crate::rope::Scaling {
    if rs.kind.as_deref() == Some("yarn")
        && let Some(factor) = rs.factor.filter(|&f| f.is_finite() && f > 1.0)
    {
        // a missing original length is the training context, as in the GGUF reference
        let orig = rs
            .original_context_length
            .filter(|&n| n > 0)
            .or(context_length.filter(|&n| n > 0))
            .unwrap_or(YARN_DEFAULT_CONTEXT) as f64;
        let beta_fast = rs.yarn_beta_fast.filter(|&b| b.is_finite() && b > 0.0).unwrap_or(32.0);
        let beta_slow = rs.yarn_beta_slow.filter(|&b| b.is_finite() && b > 0.0).unwrap_or(1.0);
        let attention_factor = if matches!(arch, Arch::DeepSeek2 | Arch::Glm5Next | Arch::DeepSeek41) {
            1.0
        } else {
            let base_af = match rs.yarn_log_mul.filter(|&v| v.is_finite() && v > 0.0) {
                Some(m) => reference::rope::yarn_mscale(factor, 1.0) / reference::rope::yarn_mscale(factor, m),
                None => reference::rope::yarn_mscale(factor, 1.0),
            };
            base_af * rs.attn_factor.filter(|&v| v.is_finite() && v > 0.0).unwrap_or(1.0)
        };
        crate::rope::Scaling::Yarn {
            factor,
            original_max_position_embeddings: orig,
            beta_fast,
            beta_slow,
            truncate: true,
            attention_factor,
        }
    } else {
        crate::rope::Scaling::default()
    }
}

/// (layer, part) of a tensor name: `blk.3.attn_q.weight` -> (Some(3), "attn_q"); top-level
/// tensors -> (None, "").
pub(super) fn layer_part(name: &str) -> (Option<usize>, &str) {
    match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((l, rest)) => (l.parse().ok(), rest.split('.').next().unwrap_or("")),
        None => (None, ""),
    }
}

/// [`unpermute_rows`] on raw rows of `row_bytes` bytes each (quantised blocks): whole rows
/// move, so it is exact for any block format.
pub(super) fn unpermute_raw_rows(raw: &[u8], row_bytes: usize, heads: usize, head_dim: usize) -> Result<Vec<u8>> {
    let rows = heads.checked_mul(head_dim).ok_or_else(|| Error::Format("GGUF Q/K rows overflow".into()))?;
    if !head_dim.is_multiple_of(2) || row_bytes == 0 || rows.checked_mul(row_bytes) != Some(raw.len()) {
        return Err(Error::Format(format!(
            "cannot un-permute {} bytes as {heads} heads of {head_dim} rows of {row_bytes} bytes",
            raw.len()
        )));
    }
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                // stored row h*hd + 2i + j is Hugging Face row h*hd + j*hd/2 + i
                let (src, dst) = (h * head_dim + 2 * i + j, h * head_dim + j * half + i);
                out[dst * row_bytes..(dst + 1) * row_bytes].copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// The Hugging Face name of a tensor of a file of architecture `arch`: [`hf_name`], plus the
/// MoE tensors (`gguf::moe`) and the Qwen3.5 linear-attention ones (`gguf::hybrid`).
pub fn hf_name_for(arch: Arch, gguf: &str, layers: usize) -> Option<String> {
    let layer = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.'));
    let Some((i, p)) = layer.and_then(|(l, p)| l.parse::<usize>().ok().filter(|&i| i < layers && l == i.to_string()).map(|i| (i, p))) else {
        return hf_name(gguf, layers);
    };
    let (base, suffix) = p.split_once('.').map_or((p, None), |(b, s)| (b, Some(s)));
    let moe_mod = || super::moe::hf_module(base).filter(|_| suffix == Some("weight") || (base == "exp_probs_b" && suffix == Some("bias"))).map(|m| format!("{m}.{}", suffix.unwrap_or("weight")));
    let module = match arch {
        Arch::Llama | Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Llama4 | Arch::MiniCpm5Moe => moe_mod(),
        Arch::Qwen35 => super::hybrid::hf_module(base, suffix),
        Arch::Qwen35Moe | Arch::Qwen4Exp => moe_mod().or_else(|| super::hybrid::hf_module(base, suffix)),
        Arch::Phi3 => super::moe::phi3_hf_module(base, suffix),
        _ => None,
    };
    match module {
        Some(m) => Some(format!("model.layers.{i}.{m}")),
        // qwen35 / qwen35moe name post_attention_layernorm `post_attention_norm`, never `ffn_norm`;
        // phi3 fuses gate+up in `ffn_up` and never carries a separate `ffn_gate`.
        None if (arch.is_hybrid() && base == "ffn_norm") || (arch == Arch::Phi3 && base == "ffn_gate") => None,
        None => hf_name(gguf, layers),
    }
}

/// Loader-equivalent projection shapes from the GGUF directory, before views or weights exist.
pub(crate) fn projection_header_shapes(
    g: &super::Gguf,
    arch: Arch,
    c: &crate::nn::Config,
) -> Result<std::collections::BTreeMap<String, Vec<usize>>> {
    let mut shapes = std::collections::BTreeMap::new();
    let folded = if arch == Arch::MiniCpm5Moe {
        Some(g.folded_attention_gates("minicpm5_moe", c.num_layers)?)
    } else {
        None
    };
    for tensor in g.tensors() {
        if g.is_nvfp4_scale_of(&tensor.name) {
            continue;
        }
        let (layer, part) = layer_part(&tensor.name);
        let mut shape = tensor.shape();
        if let Some(i) = layer.filter(|&i| i < c.num_layers)
            && tensor.name == format!("blk.{i}.{part}.weight")
        {
            if let Some([(a, na), (b, nb)]) = c.hybrid.as_ref()
                .and_then(|h| super::hybrid::stacked_parts(part, &h.linear))
            {
                let [rows, fin] = shape.as_slice() else {
                    return Err(Error::Format(format!("{}: stacked projection must be 2-D", tensor.name)));
                };
                if na.checked_add(nb) != Some(*rows) {
                    return Err(Error::Format(format!("{}: unexpected stacked projection rows", tensor.name)));
                }
                for (name, rows) in [(a, na), (b, nb)] {
                    if let Some(path) = hf_name_for(arch, &format!("blk.{i}.{name}.weight"), c.num_layers) {
                        shapes.insert(path, vec![rows, *fin]);
                    }
                }
                continue;
            }
            if arch == Arch::MuseGlimmer && part == "attn_gate" {
                shapes.insert(format!("model.layers.{i}.self_attn.gate_proj.weight"), shape);
                continue;
            }
            if folded.as_ref().is_some_and(|f| !f[i]) && part == "attn_q" {
                let gate = g.info(&format!("blk.{i}.attn_gate.weight"))
                    .filter(|gate| gate.ty == tensor.ty && gate.shape() == shape);
                if gate.is_none() || shape.len() != 2 {
                    return Err(Error::Format(format!("{}: invalid paired query and gate projections", tensor.name)));
                }
                shape[0] = shape[0].checked_mul(2)
                    .ok_or_else(|| Error::Format(format!("{}: paired query and gate width overflows", tensor.name)))?;
            }
        }
        if let Some(name) = hf_name_for(arch, &tensor.name, c.num_layers) {
            shapes.insert(name, shape);
        }
    }
    Ok(shapes)
}

/// The Hugging Face name of a GGUF reference tensor name, for layers `0..layers`.
pub fn hf_name(gguf: &str, layers: usize) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    if suffix != "weight" && suffix != "bias" {
        return None;
    }
    let top = match base {
        "token_embd" => Some("model.embed_tokens"),
        "output_norm" => Some("model.norm"),
        "output" => Some("lm_head"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(format!("{t}.{suffix}"));
    }
    let rest = base.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let i = layer.parse::<usize>().ok().filter(|&i| i < layers && layer == i.to_string())?;
    let module = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{module}.{suffix}"))
}

/// Undo the GGUF reference's Q/K permutation for `heads` heads of `head_dim` rows: stored row
/// `h*hd + 2i + j` is Hugging Face row `h*hd + j*hd/2 + i`. `a` is [heads*hd, ...] (a
/// weight) or [heads*hd] (a bias). A pure reordering, so exact.
pub fn unpermute_rows(a: &Array, heads: usize, head_dim: usize) -> Result<Array> {
    let rows = a.shape().first().copied().unwrap_or(0);
    if !head_dim.is_multiple_of(2) || heads.checked_mul(head_dim) != Some(rows) {
        return Err(Error::Format(format!("cannot un-permute {:?} as {heads} heads of {head_dim}", a.shape())));
    }
    let rest = &a.shape()[1..];
    let mut split = vec![heads, head_dim / 2, 2];
    split.extend_from_slice(rest);
    let mut perm = vec![0, 2, 1];
    perm.extend(3..split.len());
    a.try_reshape(&split)?.try_transpose(&perm)?.try_reshape(a.shape())
}

/// A plain `llama` file's global `rope_freqs.weight` (the converters' Llama 3.1 factors, F32
/// `[head_dim / 2]`), when it is the only RoPE scaling: llama.cpp divides each inverse
/// frequency by it. `None` otherwise (per-layer or long/short factors stay refused).
pub(super) fn llama_rope_divisors(g: &super::Gguf, mc: &ModelConfig) -> Result<Option<Vec<f32>>> {
    let rs = &mc.rope_scaling;
    if mc.arch != Arch::Llama || !rs.freq_factors || g.info("rope_freqs.weight").is_none() {
        return Ok(None);
    }
    let others = ["rope_factors_long.weight", "rope_factors_short.weight"].iter().any(|n| g.info(n).is_some())
        || g.tensors().iter().any(|t| t.name.starts_with("blk.") && t.name.contains(".rope_f"));
    if others || mc.config.rope_scaling != crate::rope::Scaling::None || !(RopeScaling { freq_factors: false, ..rs.clone() }).is_identity() {
        return Ok(None);
    }
    let half = mc.config.head_dim / 2;
    let rt = g.need("rope_freqs.weight")?;
    if rt.ty != super::GgmlType::F32 || rt.shape() != [half] {
        return Err(Error::Format(format!("rope_freqs.weight must be F32 [{half}], got {:?} {}", rt.shape(), rt.ty.name())));
    }
    let v: Vec<f32> = g.array("rope_freqs.weight")?.to_vec()?;
    crate::rope::check_dims(&crate::rope::Scaling::FreqDivisors { divisors: v.clone() }, mc.config.head_dim)?;
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_context_uses_default_only_when_both_metadata_lengths_are_missing_or_zero() {
        use crate::rope::Scaling;

        let mut rs = RopeScaling {
            kind: Some("yarn".into()),
            factor: Some(2.0),
            ..RopeScaling::default()
        };
        for (original, expected) in [
            (None, [4096.0_f64, 4096.0, 8192.0]),
            (Some(0), [4096.0, 4096.0, 8192.0]),
            (Some(2048), [2048.0, 2048.0, 2048.0]),
        ] {
            rs.original_context_length = original;
            for (context, want) in [None, Some(0), Some(8192)].into_iter().zip(expected) {
                let Scaling::Yarn { original_max_position_embeddings, .. } =
                    resolve_rope_scaling(Arch::Llama, &rs, context)
                else {
                    panic!("expected YaRN scaling for {original:?}, {context:?}");
                };
                assert_eq!(original_max_position_embeddings.to_bits(), want.to_bits());
            }
        }
    }
}
