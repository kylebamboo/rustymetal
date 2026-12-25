//! NemoChonk HF tensor name mapping, `qscale_weight` guard, and schedule planning for [`super`].

use super::super::{ConvertOptions, PlannedTensor, ferr, tensor_type, unsup};
use super::NcHparams;
use super::io::{NcSource, ShardEntry, is_float_dtype};
use crate::gguf::GgmlType;
use crate::nemochonk::WIDE_RESIDUAL_STREAMS;
use crate::safetensors::{TensorInfo as StTensorInfo, parse_header_from_fd};
use crate::{Error, Result};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::PathBuf;

fn strip_nc_prefix(name: &str) -> Option<&str> {
    if name.starts_with("vision_")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("mtp_")
        || name.starts_with("model.mtp_")
    {
        return None;
    }
    let s = name.strip_prefix("language_model.").unwrap_or(name);
    let s = s.strip_prefix("model.").unwrap_or(s);
    Some(s)
}

fn normalize_block_key(
    stripped: &str,
    layer_to_block: &[usize],
    n_blocks: usize,
    use_direct_blocks: bool,
) -> Option<(usize, String)> {
    let rest = stripped.strip_prefix("layers.")?;
    let (idx_s, part) = rest.split_once('.')?;
    let idx: usize = idx_s.parse().ok()?;
    let bid = if use_direct_blocks {
        (idx < n_blocks).then_some(idx)?
    } else {
        *layer_to_block.get(idx)?
    };
    Some((bid, part.to_string()))
}

fn map_block_part(part: &str, is_gdp: bool) -> Option<(&'static str, bool, bool)> {
    // Returns (gguf_suffix, force_f32, is_gdp_reorder)
    match part {
        "attention_norm.weight" | "input_layernorm.weight" => Some(("attn_norm.weight", true, false)),
        "ffn_norm.weight" | "post_attention_layernorm.weight" => Some(("ffn_norm.weight", true, false)),
        "shortcut_moe_pre_norm.weight" => Some(("ffn_pre_exp_norm.weight", true, false)),
        "routed_expert_norm.weight" => Some(("ffn_routed_norm.weight", true, false)),
        "attention.wq.weight" | "self_attn.q_proj.weight" => Some(("attn_q.weight", false, false)),
        "attention.wk.weight" | "self_attn.k_proj.weight" => Some(("attn_k.weight", false, is_gdp)),
        "attention.wv.weight" | "self_attn.v_proj.weight" => Some(("attn_v.weight", false, is_gdp)),
        "attention.wo.weight" | "self_attn.o_proj.weight" => Some(("attn_output.weight", false, false)),
        "attention.wo_gate.weight" if is_gdp => Some(("attn_gate.weight", false, false)),
        "attention.w_decay.weight" if is_gdp => Some(("ssm_alpha.weight", false, false)),
        "attention.w_beta.weight" if is_gdp => Some(("ssm_beta.weight", false, true)),
        "attention.decay.dt_bias" | "attention.decay.dt_bias.bias" if is_gdp => Some(("ssm_dt.bias", true, false)),
        "attention.o_norm.weight" if is_gdp => Some(("ssm_norm.weight", true, false)),
        "attention.indexer.q_input_norm.weight" if !is_gdp => Some(("indexer.q_norm.weight", true, false)),
        "attention.indexer.q_input_norm.bias" if !is_gdp => Some(("indexer.q_norm.bias", true, false)),
        "attention.indexer.k_norm.weight" if !is_gdp => Some(("indexer.k_norm.weight", true, false)),
        "attention.indexer.k_norm.bias" if !is_gdp => Some(("indexer.k_norm.bias", true, false)),
        "attention.indexer.wq_b.weight" if !is_gdp => Some(("indexer.attn_q_b.weight", true, false)),
        "attention.indexer.wk.weight" if !is_gdp => Some(("indexer.attn_k.weight", false, false)),
        "attention.indexer.weights_proj.weight" if !is_gdp => Some(("indexer.proj.weight", true, false)),
        "ffn.ffn.w1.weight" | "mlp.up_proj.weight" => Some(("ffn_up.weight", false, false)),
        "ffn.ffn.w2.weight" | "mlp.down_proj.weight" => Some(("ffn_down.weight", false, false)),
        "gate.weight" | "mlp.gate.weight" => Some(("ffn_gate_inp.weight", true, false)),
        "router_biases" | "router_biases.bias" => Some(("exp_probs_b.bias", true, false)),
        "routed_expert_down_proj.weight" => Some(("ffn_latent_down.weight", false, false)),
        "routed_expert_up_proj.weight" => Some(("ffn_latent_up.weight", false, false)),
        "shared_experts.w1.weight" => Some(("ffn_up_shexp.weight", false, false)),
        "shared_experts.w2.weight" => Some(("ffn_down_shexp.weight", false, false)),
        _ => None,
    }
}

/// Scan shard headers (0 `mmap`), validate `qscale_weight` / float dtypes, and build the GGUF plan.
pub(super) fn plan_tensors(
    paths: &[PathBuf],
    files: &mut [File],
    hp: &NcHparams,
    opts: &ConvertOptions,
) -> Result<(Vec<PlannedTensor>, Vec<NcSource>)> {
    let mut raw_index: HashMap<String, ShardEntry> = HashMap::new();
    let mut ordered_names: Vec<String> = Vec::new();
    for (si, (p, file)) in paths.iter().zip(files).enumerate() {
        let (data_start, infos, _) = parse_header_from_fd(file, p)?;
        let mut sorted: Vec<StTensorInfo> = infos;
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        for t in sorted {
            let file_offset = u64::try_from(
                data_start
                    .checked_add(t.begin)
                    .ok_or_else(|| ferr("offset overflow"))?,
            )
            .map_err(|_| ferr("offset overflow"))?;
            let entry = ShardEntry {
                shard: si,
                file_offset,
                nbytes: t.end - t.begin,
                dtype: t.dtype,
                shape: t.shape,
            };
            if raw_index.contains_key(&t.name) {
                return Err(ferr(format!("duplicate tensor {:?} across safetensors shards", t.name)));
            }
            ordered_names.push(t.name.clone());
            raw_index.insert(t.name, entry);
        }
    }

    let mut skipped_qscale = 0usize;
    let mut kept: Vec<(String, ShardEntry)> = Vec::new();
    for name in &ordered_names {
        let Some(entry) = raw_index.get(name) else { continue };
        let Some(stripped) = strip_nc_prefix(name) else { continue };
        if let Some(base) = name.strip_suffix(".qscale_weight") {
            let sibling_name = format!("{base}.weight");
            let ok = raw_index
                .get(&sibling_name)
                .is_some_and(|s| is_float_dtype(&s.dtype));
            if !ok {
                return Err(Error::Format(format!(
                    "HF conversion: orphan qscale_weight {name:?} without float sibling weight"
                )));
            }
            skipped_qscale += 1;
            continue;
        }
        if !is_float_dtype(&entry.dtype) {
            return Err(Error::Unsupported(format!(
                "HF conversion: tensor {name:?} has unsupported dtype {}",
                entry.dtype
            )));
        }
        kept.push((stripped.to_string(), entry.clone()));
    }
    if skipped_qscale > 0 {
        eprintln!(
            "hf_to_gguf: note: skipping {skipped_qscale} BF16 qscale_weight metadata tensors (weights already scaled)"
        );
    }

    let max_layer_idx = kept
        .iter()
        .filter_map(|(n, _)| n.strip_prefix("layers.")?.split('.').next()?.parse::<usize>().ok())
        .max()
        .unwrap_or(0);
    let use_direct_blocks = max_layer_idx < hp.blocks.len() && hp.blocks.len() < hp.layer_to_block.len();

    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut sources: Vec<NcSource> = Vec::new();
    let mut conv_parts: BTreeMap<usize, [Option<ShardEntry>; 3]> = BTreeMap::new();
    let mut exp_w1: BTreeMap<usize, BTreeMap<usize, ShardEntry>> = BTreeMap::new();
    let mut exp_w2: BTreeMap<usize, BTreeMap<usize, ShardEntry>> = BTreeMap::new();

    let mut push = |hf_name: String, name: String, dims: Vec<usize>, src_dtype: String, ty: GgmlType, src: NcSource| {
        planned.push(PlannedTensor { hf_name, name, dims, src_dtype, ty });
        sources.push(src);
    };

    for (stripped, entry) in kept {
        match stripped.as_str() {
            "tok_embeddings.weight" | "embed_tokens.weight" => {
                let dims: Vec<usize> = entry.shape.iter().rev().copied().collect();
                let ty = tensor_type("token_embd.weight", dims.len(), opts.outtype);
                push(stripped, "token_embd.weight".into(), dims, entry.dtype.clone(), ty, NcSource::Direct(entry));
                continue;
            }
            "norm.weight" => {
                let dims: Vec<usize> = entry.shape.iter().rev().copied().collect();
                push(stripped, "output_norm.weight".into(), dims, entry.dtype.clone(), GgmlType::F32, NcSource::Direct(entry));
                continue;
            }
            "output.weight" | "lm_head.weight" => {
                let dims: Vec<usize> = entry.shape.iter().rev().copied().collect();
                let ty = tensor_type("output.weight", dims.len(), opts.outtype);
                push(stripped, "output.weight".into(), dims, entry.dtype.clone(), ty, NcSource::Direct(entry));
                continue;
            }
            "wide_residual_readout.read_logit" | "wide_residual_readout.read_logit.weight" => {
                push(
                    stripped,
                    "hc_head_read.weight".into(),
                    vec![WIDE_RESIDUAL_STREAMS],
                    entry.dtype.clone(),
                    GgmlType::F32,
                    NcSource::WideSigmoid { entry, scale2: false },
                );
                continue;
            }
            _ => {}
        }
        let Some((bid, part)) = normalize_block_key(&stripped, &hp.layer_to_block, hp.blocks.len(), use_direct_blocks) else {
            return Err(unsup(format!("tensor {stripped:?} has no GGUF counterpart for nemochonk")));
        };
        let is_gdp = hp.blocks[bid].is_gdp;

        if let Some(erest) = part.strip_prefix("experts.") {
            let mut it = erest.split('.');
            if let (Some(eid_s), Some(proj), Some("weight"), None) = (it.next(), it.next(), it.next(), it.next())
                && let Ok(eid) = eid_s.parse::<usize>()
            {
                match proj {
                    "w1" => {
                        exp_w1.entry(bid).or_default().insert(eid, entry);
                        continue;
                    }
                    "w2" => {
                        exp_w2.entry(bid).or_default().insert(eid, entry);
                        continue;
                    }
                    _ => {}
                }
            }
            return Err(unsup(format!("tensor {stripped:?} has no GGUF counterpart for nemochonk")));
        }

        if is_gdp {
            let slot = match part.as_str() {
                "attention.q_conv1d.weight" => Some(0),
                "attention.k_conv1d.weight" => Some(1),
                "attention.v_conv1d.weight" => Some(2),
                _ => None,
            };
            if let Some(idx) = slot {
                conv_parts.entry(bid).or_insert([None, None, None])[idx] = Some(entry);
                continue;
            }
        }

        if let Some((gname, src, hc_dims)) = map_precomputed(&part, bid, is_gdp, hp, &entry) {
            push(stripped, gname, hc_dims, entry.dtype.clone(), GgmlType::F32, src);
            continue;
        }

        let Some((suffix, force_f32, reorder)) = map_block_part(&part, is_gdp) else {
            return Err(unsup(format!("tensor {stripped:?} has no GGUF counterpart for nemochonk")));
        };
        let gname = format!("blk.{bid}.{suffix}");
        let dims: Vec<usize> = entry.shape.iter().rev().copied().collect();
        let ty = if force_f32 { GgmlType::F32 } else { tensor_type(&gname, dims.len(), opts.outtype) };
        let src = if reorder {
            NcSource::GdpReorderRows { entry: entry.clone(), heads: hp.gdp_heads }
        } else {
            NcSource::Direct(entry.clone())
        };
        push(stripped, gname, dims, entry.dtype, ty, src);
    }

    for (bid, [q, k, v]) in conv_parts {
        let (Some(q), Some(k), Some(v)) = (q, k, v) else {
            return Err(ferr(format!("block {bid}: incomplete q/k/v_conv1d.weight set")));
        };
        let (qc, qk) = conv_shape_2d(&q.shape, bid, "q")?;
        let (kc, kk_k) = conv_shape_2d(&k.shape, bid, "k")?;
        let (vc, vk) = conv_shape_2d(&v.shape, bid, "v")?;
        if qk != hp.gdp_conv || kk_k != hp.gdp_conv || vk != hp.gdp_conv {
            return Err(ferr(format!(
                "block {bid}: q/k/v_conv1d kernel widths ({qk}, {kk_k}, {vk}) must all equal {}",
                hp.gdp_conv
            )));
        }
        let conv_dim = qc
            .checked_add(kc)
            .and_then(|s| s.checked_add(vc))
            .ok_or_else(|| ferr(format!("block {bid}: conv_dim overflow")))?;
        push(
            format!("layers.{bid}.attention.conv1d.weight"),
            format!("blk.{bid}.ssm_conv1d.weight"),
            vec![hp.gdp_conv, conv_dim],
            q.dtype.clone(),
            GgmlType::F32,
            NcSource::GdpConvCat { q, k, v, heads: hp.gdp_heads, k_rows: kc, v_rows: vc },
        );
    }

    for (bid, kind_name, map) in exp_w1
        .into_iter()
        .map(|(b, m)| (b, "ffn_up_exps.weight", m))
        .chain(exp_w2.into_iter().map(|(b, m)| (b, "ffn_down_exps.weight", m)))
    {
        if hp.num_experts == 0 {
            return Err(ferr(format!("block {bid} {kind_name}: num_experts must be > 0")));
        }
        if map.len() != hp.num_experts {
            return Err(ferr(format!(
                "block {bid} {kind_name}: found {} experts, expected {}",
                map.len(),
                hp.num_experts
            )));
        }
        let mut experts = Vec::with_capacity(hp.num_experts);
        let mut want_dims: Option<(usize, usize)> = None;
        for eid in 0..hp.num_experts {
            let e = map.get(&eid).ok_or_else(|| ferr(format!("block {bid}: missing expert {eid}")))?;
            let &[r, c] = e.shape.as_slice() else {
                return Err(ferr(format!(
                    "block {bid} {kind_name} expert {eid}: expected 2-D [rows, cols], got {:?}",
                    e.shape
                )));
            };
            if r == 0 || c == 0 {
                return Err(ferr(format!(
                    "block {bid} {kind_name} expert {eid}: empty shape {:?}",
                    e.shape
                )));
            }
            match want_dims {
                None => want_dims = Some((r, c)),
                Some((wr, wc)) if (r, c) != (wr, wc) => {
                    return Err(ferr(format!(
                        "block {bid} {kind_name} expert {eid}: shape [{r}, {c}] != [{wr}, {wc}]"
                    )));
                }
                Some(_) => {}
            }
            experts.push(e.clone());
        }
        let Some((rows, cols)) = want_dims else {
            return Err(ferr(format!("block {bid} {kind_name}: empty expert list")));
        };
        let src_dt = experts[0].dtype.clone();
        push(
            format!("layers.{bid}.experts.*.{kind_name}"),
            format!("blk.{bid}.{kind_name}"),
            vec![cols, rows, hp.num_experts],
            src_dt,
            opts.outtype,
            NcSource::ExpertSlabs { experts, rows },
        );
    }

    for req in ["token_embd.weight", "output_norm.weight", "hc_head_read.weight"] {
        if !planned.iter().any(|t| t.name == req) {
            return Err(ferr(format!("nemochonk: missing required root tensor {req:?}")));
        }
    }

    Ok((planned, sources))
}

fn conv_shape_2d(shape: &[usize], bid: usize, which: &str) -> Result<(usize, usize)> {
    match shape {
        &[c, k] | &[c, 1, k] if c > 0 && k > 0 => Ok((c, k)),
        _ => Err(ferr(format!(
            "block {bid}: {which}_conv1d.weight must be 2-D [C, K] or 3-D [C, 1, K], got {shape:?}"
        ))),
    }
}

fn map_precomputed(
    part: &str,
    bid: usize,
    is_gdp: bool,
    hp: &NcHparams,
    entry: &ShardEntry,
) -> Option<(String, NcSource, Vec<usize>)> {
    let s3 = vec![WIDE_RESIDUAL_STREAMS];
    let s33 = vec![WIDE_RESIDUAL_STREAMS, WIDE_RESIDUAL_STREAMS];
    match part {
        "attention_connection.reader.read_logit" | "attention_connection.reader.read_logit.weight" => {
            Some((format!("blk.{bid}.hc_attn_read.weight"), NcSource::WideSigmoid { entry: entry.clone(), scale2: false }, s3))
        }
        "attention_connection.writer.write_logit" | "attention_connection.writer.write_logit.weight" => {
            Some((format!("blk.{bid}.hc_attn_write.weight"), NcSource::WideSigmoid { entry: entry.clone(), scale2: true }, s3))
        }
        "attention_connection.writer.discount.retention_logit"
        | "attention_connection.writer.discount.retention_logit.weight" => {
            Some((format!("blk.{bid}.hc_attn_mix.weight"), NcSource::WideRetentionDiag { entry: entry.clone(), max_forget: hp.max_forget }, s33))
        }
        "ffn_connection.reader.read_logit" | "ffn_connection.reader.read_logit.weight" => {
            Some((format!("blk.{bid}.hc_ffn_read.weight"), NcSource::WideSigmoid { entry: entry.clone(), scale2: false }, s3))
        }
        "ffn_connection.writer.write_logit" | "ffn_connection.writer.write_logit.weight" => {
            Some((format!("blk.{bid}.hc_ffn_write.weight"), NcSource::WideSigmoid { entry: entry.clone(), scale2: true }, s3))
        }
        "ffn_connection.writer.discount.retention_logit"
        | "ffn_connection.writer.discount.retention_logit.weight" => {
            Some((format!("blk.{bid}.hc_ffn_mix.weight"), NcSource::WideRetentionDiag { entry: entry.clone(), max_forget: hp.max_forget }, s33))
        }
        "shortcut_moe_reader.read_logit" | "shortcut_moe_reader.read_logit.weight" => {
            Some((format!("blk.{bid}.hc_moe_read.weight"), NcSource::WideSigmoid { entry: entry.clone(), scale2: false }, s3))
        }
        "attention.decay.A_log" | "attention.decay.A_log.weight" if is_gdp => {
            Some((format!("blk.{bid}.ssm_a.weight"), NcSource::SsmNegExp(entry.clone()), vec![hp.gdp_heads]))
        }
        _ => None,
    }
}
