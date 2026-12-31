//! Inverse HF -> GGUF tensor name maps, shape checks, `gemma-embedding` zero-centred norm
//! routing (`w + 1.0` in F32), and tensor completeness checks for bidirectional encoders.

use super::encoder::EncParams;
use super::hybrid_moe::TensorSource;
use super::{HfArch, PlannedTensor, ferr, tensor_type, unsup};
use crate::gguf::GgmlType;
use crate::safetensors::{DiskSafeTensors, TensorInfo};
use crate::Result;
use std::collections::BTreeSet;

/// Plan all root-shard encoder tensors for `hp`, returning `(tensors, sources)`.
pub(super) fn plan_root_tensors(
    shards: &[DiskSafeTensors],
    hp: &EncParams,
    outtype: GgmlType,
) -> Result<(Vec<PlannedTensor>, Vec<TensorSource>)> {
    let has_t5_enc_emb = hp.arch == HfArch::T5Encoder
        && shards
            .iter()
            .any(|st| st.tensors().iter().any(|t| t.name == "encoder.embed_tokens.weight"));

    let mut tensors = Vec::new();
    let mut sources = Vec::new();
    for (si, st) in shards.iter().enumerate() {
        let mut infos: Vec<TensorInfo> = st.tensors().to_vec();
        infos.sort_by(|a, b| a.name.cmp(&b.name));
        for t in infos {
            // T5 tied checkpoints may store both `encoder.embed_tokens.weight` and `shared.weight`;
            // `T5EncoderModel::load` prefers `encoder.embed_tokens.weight` when present.
            if has_t5_enc_emb && t.name == "shared.weight" {
                continue;
            }
            let Some((gg_name, zc_norm)) = map_encoder_tensor(&t.name, hp)? else {
                continue;
            };
            if !matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(unsup(format!("tensor {:?} has dtype {}", t.name, t.dtype)));
            }
            validate_tensor_shape(&t.name, &gg_name, &t.shape, hp)?;
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let (ty, src) = if zc_norm {
                (GgmlType::F32, TensorSource::ZeroCentredNorm { shard: si, hf_name: t.name.clone() })
            } else {
                (
                    tensor_type(&gg_name, dims.len(), outtype),
                    TensorSource::Direct { shard: si, hf_name: t.name.clone() },
                )
            };
            tensors.push(PlannedTensor {
                hf_name: t.name,
                name: gg_name,
                dims,
                src_dtype: t.dtype,
                ty,
            });
            sources.push(src);
        }
    }
    Ok((tensors, sources))
}

/// Map one HF SafeTensors name to `(gguf_name, is_zero_centred_norm)`, or `Ok(None)` for
/// non-persistent buffers (`embeddings.position_ids`, `.rotary_emb.inv_freq`, and unused
/// `pooler.dense.{weight,bias}` on BERT/RoBERTa/Jina-BERT v2 embedding checkpoints).
fn map_encoder_tensor(hf: &str, hp: &EncParams) -> Result<Option<(String, bool)>> {
    if hf.ends_with(".rotary_emb.inv_freq") || hf == "rotary_emb.inv_freq" {
        return Ok(None);
    }
    match hp.arch {
        HfArch::Bert | HfArch::Roberta | HfArch::NomicBert | HfArch::JinaBertV2 => {
            map_bert_family(hf, hp).map(|o| o.map(|n| (n, false)))
        }
        HfArch::EuroBert => map_eurobert(hf, hp).map(|n| Some((n, false))),
        HfArch::T5Encoder => map_t5_encoder(hf, hp).map(|o| o.map(|n| (n, false))),
        HfArch::GemmaEmbedding => map_gemma_embedding(hf, hp),
        _ => Err(unsup("non-encoder architecture in encoder planner")),
    }
}

fn strip_bert_prefix(hf: &str, arch: HfArch) -> &str {
    match arch {
        HfArch::Bert | HfArch::JinaBertV2 => hf.strip_prefix("bert.").unwrap_or(hf),
        HfArch::Roberta => hf
            .strip_prefix("roberta.")
            .or_else(|| hf.strip_prefix("xlm_roberta."))
            .or_else(|| hf.strip_prefix("camembert."))
            .unwrap_or(hf),
        HfArch::NomicBert => hf.strip_prefix("nomic_bert.").unwrap_or(hf),
        _ => hf,
    }
}

fn norm_wb(suffix: &str) -> Option<&'static str> {
    match suffix {
        "weight" | "gamma" => Some("weight"),
        "bias" | "beta" => Some("bias"),
        _ => None,
    }
}

fn map_bert_family(hf: &str, hp: &EncParams) -> Result<Option<String>> {
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for {}", hp.arch.gguf_name()));
    let s = strip_bert_prefix(hf, hp.arch);
    if s == "embeddings.position_ids" {
        return Ok(None);
    }
    if matches!(hp.arch, HfArch::Bert | HfArch::Roberta | HfArch::JinaBertV2)
        && matches!(s, "pooler.dense.weight" | "pooler.dense.bias")
    {
        return Ok(None);
    }
    let (base, raw_suf) = s.rsplit_once('.').ok_or_else(bad)?;
    match base {
        "embeddings.word_embeddings" if raw_suf == "weight" => {
            return Ok(Some("token_embd.weight".into()));
        }
        "embeddings.position_embeddings"
            if raw_suf == "weight" && matches!(hp.arch, HfArch::Bert | HfArch::Roberta) =>
        {
            return Ok(Some("position_embd.weight".into()));
        }
        "embeddings.token_type_embeddings" if raw_suf == "weight" => {
            if hp.type_vocab_size == 0 {
                return Ok(None);
            }
            return Ok(Some("token_types.weight".into()));
        }
        "embeddings.LayerNorm" => {
            let suf = norm_wb(raw_suf).ok_or_else(bad)?;
            return Ok(Some(format!("token_embd_norm.{suf}")));
        }
        "emb_ln" if hp.arch == HfArch::NomicBert => {
            let suf = norm_wb(raw_suf).ok_or_else(bad)?;
            return Ok(Some(format!("token_embd_norm.{suf}")));
        }
        "dense_2" | "dense_3" | "dense_4" if matches!(raw_suf, "weight" | "bias") => {
            return Ok(Some(format!("{base}.{raw_suf}")));
        }
        _ => {}
    }

    if hp.arch == HfArch::NomicBert {
        let rest = base.strip_prefix("encoder.layers.").ok_or_else(bad)?;
        let (l_str, part) = rest.split_once('.').ok_or_else(bad)?;
        let i = parse_layer(l_str, hp.layers).ok_or_else(bad)?;
        let (gg_part, is_ln) = match part {
            "attn.Wqkv" => ("attn_qkv", false),
            "attn.q_proj" => ("attn_q", false),
            "attn.k_proj" => ("attn_k", false),
            "attn.v_proj" => ("attn_v", false),
            "attn.out_proj" => ("attn_output", false),
            "norm1" => ("attn_output_norm", true),
            "mlp.fc11" => ("ffn_up", false),
            "mlp.fc12" => ("ffn_gate", false),
            "mlp.fc2" => ("ffn_down", false),
            "norm2" => ("layer_output_norm", true),
            _ => return Err(bad()),
        };
        let suf = if is_ln {
            norm_wb(raw_suf).ok_or_else(bad)?
        } else if matches!(raw_suf, "weight" | "bias") {
            raw_suf
        } else {
            return Err(bad());
        };
        return Ok(Some(format!("blk.{i}.{gg_part}.{suf}")));
    }

    let rest = base.strip_prefix("encoder.layer.").ok_or_else(bad)?;
    let (l_str, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = parse_layer(l_str, hp.layers).ok_or_else(bad)?;
    let jina = hp.arch == HfArch::JinaBertV2;
    let (gg_part, is_ln) = match part {
        "attention.self.qkv" if !jina => ("attn_qkv", false),
        "attention.self.query" => ("attn_q", false),
        "attention.self.key" => ("attn_k", false),
        "attention.self.value" => ("attn_v", false),
        "attention.output.dense" => ("attn_output", false),
        "attention.output.LayerNorm" => ("attn_output_norm", true),
        "intermediate.dense" if !jina => ("ffn_up", false),
        "output.dense" if !jina => ("ffn_down", false),
        "output.LayerNorm" if !jina => ("layer_output_norm", true),
        "mlp.gated_layers" if jina => ("ffn_up", false),
        "mlp.wo" if jina => ("ffn_down", false),
        "mlp.layernorm" if jina => ("layer_output_norm", true),
        _ => return Err(bad()),
    };
    let suf = if is_ln {
        norm_wb(raw_suf).ok_or_else(bad)?
    } else if matches!(raw_suf, "weight" | "bias") {
        raw_suf
    } else {
        return Err(bad());
    };
    Ok(Some(format!("blk.{i}.{gg_part}.{suf}")))
}

fn map_eurobert(hf: &str, hp: &EncParams) -> Result<String> {
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for eurobert"));
    let (base, suf) = hf.rsplit_once('.').ok_or_else(bad)?;
    if !matches!(suf, "weight" | "bias") {
        return Err(bad());
    }
    if matches!(base, "dense_2" | "dense_3" | "dense_4") {
        return Ok(hf.into());
    }
    let base = base.strip_prefix("model.").unwrap_or(base);
    match base {
        "embed_tokens" if suf == "weight" => return Ok("token_embd.weight".into()),
        "norm" if suf == "weight" => return Ok("output_norm.weight".into()),
        _ => {}
    }
    let rest = base.strip_prefix("layers.").ok_or_else(bad)?;
    let (l_str, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = parse_layer(l_str, hp.layers).ok_or_else(bad)?;
    let gg_part = match part {
        "input_layernorm" if suf == "weight" => "attn_norm",
        "post_attention_layernorm" if suf == "weight" => "ffn_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        _ => return Err(bad()),
    };
    Ok(format!("blk.{i}.{gg_part}.{suf}"))
}

fn map_t5_encoder(hf: &str, hp: &EncParams) -> Result<Option<String>> {
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for t5encoder"));
    let (base, suf) = hf.rsplit_once('.').ok_or_else(bad)?;
    if suf != "weight" && suf != "bias" {
        return Err(bad());
    }
    match base {
        "encoder.embed_tokens" | "shared" | "embed_tokens" if suf == "weight" => {
            return Ok(Some("token_embd.weight".into()));
        }
        "encoder.final_layer_norm" | "final_layer_norm" if suf == "weight" => {
            return Ok(Some("enc.output_norm.weight".into()));
        }
        "dense_2" | "dense_3" | "dense_4" => return Ok(Some(format!("{base}.{suf}"))),
        _ => {}
    }
    let rest = base
        .strip_prefix("encoder.block.")
        .or_else(|| base.strip_prefix("block."))
        .ok_or_else(bad)?;
    let (l_str, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = parse_layer(l_str, hp.layers).ok_or_else(bad)?;
    let gg_part = match part {
        "layer.0.layer_norm" if suf == "weight" => "attn_norm",
        "layer.0.SelfAttention.q" => "attn_q",
        "layer.0.SelfAttention.k" => "attn_k",
        "layer.0.SelfAttention.v" => "attn_v",
        "layer.0.SelfAttention.o" => "attn_o",
        "layer.0.SelfAttention.relative_attention_bias" if suf == "weight" => "attn_rel_b",
        "layer.1.layer_norm" if suf == "weight" => "ffn_norm",
        "layer.1.DenseReluDense.wi_0" if hp.is_gated_act => "ffn_gate",
        "layer.1.DenseReluDense.wi_1" if hp.is_gated_act => "ffn_up",
        "layer.1.DenseReluDense.wi" if !hp.is_gated_act => "ffn_up",
        "layer.1.DenseReluDense.wo" => "ffn_down",
        _ => return Err(bad()),
    };
    Ok(Some(format!("enc.blk.{i}.{gg_part}.{suf}")))
}

/// Map EmbeddingGemma tensors; ONLY the 7 RMSNorms (`norm` + per-layer 4-norm sandwich + `q_norm`/`k_norm`)
/// return `zc_norm = true` (`TensorSource::ZeroCentredNorm`, storing `f32(w) + 1.0` as `F32`).
fn map_gemma_embedding(hf: &str, hp: &EncParams) -> Result<Option<(String, bool)>> {
    let bad = || unsup(format!("tensor {hf:?} has no GGUF counterpart for gemma-embedding"));
    let (raw_base, suf) = hf.rsplit_once('.').ok_or_else(bad)?;
    if suf != "weight" && suf != "bias" {
        return Err(bad());
    }
    match raw_base {
        "dense_2" | "dense_3" | "dense_4" => return Ok(Some((format!("{raw_base}.{suf}"), false))),
        _ => {}
    }
    let base = raw_base.strip_prefix("model.").unwrap_or(raw_base);
    match base {
        "embed_tokens" if suf == "weight" => return Ok(Some(("token_embd.weight".into(), false))),
        "norm" if suf == "weight" => return Ok(Some(("output_norm.weight".into(), true))),
        _ => {}
    }
    let rest = base.strip_prefix("layers.").ok_or_else(bad)?;
    let (l_str, part) = rest.split_once('.').ok_or_else(bad)?;
    let i = parse_layer(l_str, hp.layers).ok_or_else(bad)?;
    let (gg_part, is_norm) = match part {
        "input_layernorm" => ("attn_norm", true),
        "self_attn.q_proj" => ("attn_q", false),
        "self_attn.k_proj" => ("attn_k", false),
        "self_attn.v_proj" => ("attn_v", false),
        "self_attn.q_norm" => ("attn_q_norm", true),
        "self_attn.k_norm" => ("attn_k_norm", true),
        "self_attn.o_proj" => ("attn_output", false),
        "post_attention_layernorm" => ("post_attention_norm", true),
        "pre_feedforward_layernorm" => ("ffn_norm", true),
        "mlp.gate_proj" => ("ffn_gate", false),
        "mlp.up_proj" => ("ffn_up", false),
        "mlp.down_proj" => ("ffn_down", false),
        "post_feedforward_layernorm" => ("post_ffw_norm", true),
        _ => return Err(bad()),
    };
    if is_norm && suf != "weight" {
        return Err(bad());
    }
    Ok(Some((format!("blk.{i}.{gg_part}.{suf}"), is_norm)))
}

fn parse_layer(s: &str, layers: usize) -> Option<usize> {
    s.parse::<usize>().ok().filter(|&i| i < layers && s == i.to_string())
}

fn validate_tensor_shape(hf: &str, gg: &str, shape: &[usize], hp: &EncParams) -> Result<()> {
    if matches!(hp.arch, HfArch::EuroBert | HfArch::JinaBertV2)
        && let Some((_, part)) = gg.strip_prefix("blk.").and_then(|rest| rest.split_once('.'))
        && let Some((stem, suffix)) = part.rsplit_once('.')
    {
        let dim = |n: usize, width: usize| n.checked_mul(width).ok_or_else(|| ferr("encoder projection width overflows usize"));
        let expected = match stem {
            "attn_q" => Some([dim(hp.heads, hp.head_dim)?, hp.hidden]),
            "attn_k" | "attn_v" => Some([dim(hp.kv_heads, hp.head_dim)?, hp.hidden]),
            "attn_output" => Some([hp.hidden, dim(hp.heads, hp.head_dim)?]),
            "ffn_up" if hp.arch == HfArch::JinaBertV2 => Some([dim(2, hp.ff)?, hp.hidden]),
            "ffn_up" | "ffn_gate" => Some([hp.ff, hp.hidden]),
            "ffn_down" => Some([hp.hidden, hp.ff]),
            _ => None,
        };
        if let Some(expected) = expected {
            let expected = if suffix == "bias" { &expected[..1] } else { &expected[..] };
            if shape != expected {
                return Err(ferr(format!("tensor {hf:?} has shape {shape:?}, expected {expected:?}")));
            }
            return Ok(());
        }
    }
    if shape.is_empty() || shape.len() > 2 {
        return Err(unsup(format!("tensor {hf:?} of shape {shape:?}")));
    }
    if gg == "token_embd.weight" && shape != [hp.vocab_size, hp.hidden] {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [{}, {}]",
            hp.vocab_size, hp.hidden
        )));
    }
    if gg == "position_embd.weight" && (shape.len() != 2 || shape[1] != hp.hidden) {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [max_pos, {}]",
            hp.hidden
        )));
    }
    if gg == "token_types.weight" && shape != [hp.type_vocab_size, hp.hidden] {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [{}, {}]",
            hp.type_vocab_size, hp.hidden
        )));
    }
    if gg.ends_with(".attn_rel_b.weight") && shape != [hp.rel_buckets, hp.heads] {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [{}, {}]",
            hp.rel_buckets, hp.heads
        )));
    }
    if (gg.ends_with(".attn_q_norm.weight") || gg.ends_with(".attn_k_norm.weight"))
        && shape != [hp.head_dim]
    {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [{}]",
            hp.head_dim
        )));
    } else if (gg.ends_with("_norm.weight") || gg.ends_with("_norm.bias"))
        && !gg.ends_with(".attn_q_norm.weight")
        && !gg.ends_with(".attn_k_norm.weight")
        && shape != [hp.hidden]
    {
        return Err(ferr(format!(
            "tensor {hf:?} has shape {shape:?}, expected [{}]",
            hp.hidden
        )));
    }
    if gg.ends_with(".bias") && shape.len() != 1 {
        return Err(ferr(format!("bias tensor {hf:?} must be 1-D, got {shape:?}")));
    }
    if gg.ends_with(".weight") && !gg.ends_with("_norm.weight") && shape.len() != 2 {
        return Err(ferr(format!("matrix tensor {hf:?} must be 2-D, got {shape:?}")));
    }
    Ok(())
}

/// Check required top-level, per-layer, and `dense_2..dense_4` tensors (and duplicate names).
pub(super) fn check_encoder_completeness(tensors: &[PlannedTensor], hp: &EncParams) -> Result<()> {
    if let Some(dup) = tensors
        .iter()
        .enumerate()
        .find(|(i, t)| tensors[..*i].iter().any(|u| u.name == t.name))
    {
        return Err(ferr(format!("tensor {:?} appears twice (as {})", dup.1.hf_name, dup.1.name)));
    }
    let have: BTreeSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let req = |name: &str| -> Result<()> {
        if have.contains(name) {
            Ok(())
        } else {
            Err(ferr(format!("no tensor maps to {name}")))
        }
    };

    req("token_embd.weight")?;
    match hp.arch {
        HfArch::Bert | HfArch::Roberta | HfArch::NomicBert | HfArch::JinaBertV2 => {
            req("token_embd_norm.weight")?;
            req("token_embd_norm.bias")?;
            if matches!(hp.arch, HfArch::Bert | HfArch::Roberta) {
                req("position_embd.weight")?;
            }
            for i in 0..hp.layers {
                let fused = have.contains(format!("blk.{i}.attn_qkv.weight").as_str());
                let sep = have.contains(format!("blk.{i}.attn_q.weight").as_str())
                    || have.contains(format!("blk.{i}.attn_k.weight").as_str())
                    || have.contains(format!("blk.{i}.attn_v.weight").as_str());
                if fused && sep {
                    return Err(ferr(format!("layer {i}: both fused attn_qkv and separate attn_q/k/v")));
                }
                if !fused {
                    for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                        req(&format!("blk.{i}.{s}"))?;
                    }
                }
                for s in [
                    "attn_output.weight",
                    "attn_output_norm.weight",
                    "attn_output_norm.bias",
                    "ffn_up.weight",
                    "ffn_down.weight",
                    "layer_output_norm.weight",
                    "layer_output_norm.bias",
                ] {
                    req(&format!("blk.{i}.{s}"))?;
                }
                if hp.arch == HfArch::NomicBert {
                    req(&format!("blk.{i}.ffn_gate.weight"))?;
                }
            }
        }
        HfArch::EuroBert => {
            req("output_norm.weight")?;
            for i in 0..hp.layers {
                for s in [
                    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
                ] {
                    req(&format!("blk.{i}.{s}.weight"))?;
                }
            }
        }
        HfArch::T5Encoder => {
            req("enc.output_norm.weight")?;
            req("enc.blk.0.attn_rel_b.weight")?;
            for i in 0..hp.layers {
                for s in [
                    "attn_norm.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_o.weight",
                    "ffn_norm.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ] {
                    req(&format!("enc.blk.{i}.{s}"))?;
                }
                if hp.is_gated_act {
                    req(&format!("enc.blk.{i}.ffn_gate.weight"))?;
                }
            }
        }
        HfArch::GemmaEmbedding => {
            req("output_norm.weight")?;
            for i in 0..hp.layers {
                for s in [
                    "attn_norm.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "attn_output.weight",
                    "post_attention_norm.weight",
                    "ffn_norm.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                    "post_ffw_norm.weight",
                ] {
                    req(&format!("blk.{i}.{s}"))?;
                }
            }
        }
        _ => {}
    }

    // Validate optional dense_2..dense_4 chain continuity and dimensions.
    let mut prev_dim = hp.hidden;
    let mut allow_next = true;
    for k in 2..=4 {
        let wn = format!("dense_{k}.weight");
        let bn = format!("dense_{k}.bias");
        if let Some(wt) = tensors.iter().find(|t| t.name == wn) {
            if !allow_next {
                return Err(ferr(format!("{wn} without dense_{}.weight", k - 1)));
            }
            if wt.dims.len() != 2 || wt.dims[0] != prev_dim {
                return Err(ferr(format!(
                    "{wn} has dims {:?}, expected in_features {prev_dim}",
                    wt.dims
                )));
            }
            let out_dim = wt.dims[1];
            if let Some(bt) = tensors.iter().find(|t| t.name == bn)
                && bt.dims.as_slice() != [out_dim]
            {
                return Err(ferr(format!("{bn} has dims {:?}, expected [{out_dim}]", bt.dims)));
            }
            prev_dim = out_dim;
        } else {
            if have.contains(bn.as_str()) {
                return Err(ferr(format!("{bn} without {wn}")));
            }
            allow_next = false;
        }
    }
    Ok(())
}
