//! NemoChonk trunk geometry and expert-count metadata for REAP slicing.

use super::{StreamReader, gguf_usize_or_first, is_hf_moe_tail, parse_blk_prefix};
use crate::gguf::{ArrayValue, Gguf, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) const MTP_EXPERT_COUNT: &str = "nemochonk.mtp.expert_count";

fn record_mtp_experts(experts: &mut Option<usize>, count: Option<usize>, name: &str) -> Result<()> {
    let Some(count) = count.filter(|&n| n > 0 && experts.is_none_or(|prev| prev == n)) else {
        return Err(Error::Format(format!("reap-slice: inconsistent NemoChonk MTP expert count in {name:?}")));
    };
    *experts = Some(count);
    Ok(())
}

/// The preserved draft may already have more experts than the trunk on a second REAP pass.
pub(super) fn nemochonk_mtp_experts(g: &Gguf, trunk_blocks: usize, trunk_experts: usize) -> Result<Option<usize>> {
    let mut present = false;
    let mut experts = g.get(MTP_EXPERT_COUNT).and_then(gguf_usize_or_first);
    for t in g.tensors() {
        if let Some((b, tail)) = parse_blk_prefix(&t.name) && b >= trunk_blocks {
            present = true;
            let tail = tail.strip_prefix("nextn.").unwrap_or(tail);
            let axis = match tail {
                "ffn_up_exps.weight" | "ffn_down_exps.weight" => 2,
                "ffn_gate_inp.weight" => 1,
                "exp_probs_b.bias" => 0,
                _ => continue,
            };
            let count = (t.dims.len() == axis + 1).then(|| t.dims[axis]);
            record_mtp_experts(&mut experts, count, &t.name)?;
        }
    }
    Ok(present.then(|| experts.unwrap_or(trunk_experts)))
}

fn hf_layers(config: &Json, declared: Option<usize>, max_layer: usize) -> Result<(usize, Vec<usize>)> {
    let Some(pattern) = config.get("hybrid_layer_pattern").and_then(Json::as_str) else {
        let count = declared.unwrap_or(0);
        return Ok((count, (0..count).collect()));
    };
    // Native HF checkpoints index the mixer and FFN separately. Each FFN belongs to the
    // preceding mixer. Match the converter's observed-index rule for direct layouts.
    let (mixers, mapped) = crate::hf_to_gguf::nemochonk::hf_layer_to_block(pattern)?;
    let layers = if max_layer < mixers && mixers < mapped.len() { (0..mixers).collect() } else { mapped };
    Ok((mixers, layers))
}

pub(super) fn hf_layer_name(name: &str) -> &str {
    let name = name.strip_prefix("language_model.").unwrap_or(name);
    name.strip_prefix("model.").unwrap_or(name)
}

fn layer_tail<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let (index, tail) = name.strip_prefix(prefix)?.split_once('.')?;
    let index = index.parse::<usize>().ok()?;
    Some((index, tail))
}

pub(super) struct HfLayout {
    pub layers: Vec<usize>,
    pub block_is_moe: Vec<bool>,
    pub is_latent: bool,
    pub mtp_experts: Option<usize>,
}

pub(super) fn scan_hf_layout(
    input: &Path, shards: &[String], root: &Json, config: &Json, declared: Option<usize>, trunk_experts: usize,
) -> Result<HfLayout> {
    let mut observed: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
    let mut routers = Vec::new();
    let mut has_mtp = false;
    for shard in shards {
        let reader = StreamReader::open(input.join(shard))?;
        for t in reader.tensors() {
            let name = hf_layer_name(&t.name);
            let (layer, tail) = if let Some((idx, tail)) = layer_tail(name, "layers.") {
                let (moe, latent) = observed.entry(idx).or_default();
                *moe |= is_hf_moe_tail(tail) || tail == "gate.weight";
                *latent |= tail.starts_with("routed_expert_");
                (Some(idx), tail)
            } else if let Some((_, tail)) = layer_tail(name, "mtp_layers.") {
                has_mtp = true;
                (None, tail)
            } else {
                continue;
            };
            let count = match tail {
                "gate.weight" | "mlp.gate.weight" | "block_sparse_moe.gate.weight" | "router.proj.weight" =>
                    (t.shape.len() == 2).then(|| t.shape[0]),
                "router_biases" | "router_biases.bias" | "gate.bias" | "exp_probs_b.bias" =>
                    (t.shape.len() == 1).then(|| t.shape[0]),
                _ => continue,
            };
            routers.push((layer, t.name.clone(), count));
        }
    }
    let max_layer = observed.last_key_value().map_or(0, |(&idx, _)| idx);
    let (mixers, layers) = hf_layers(config, declared, max_layer)?;
    let mut block_is_moe = vec![false; mixers];
    let mut is_latent = false;
    for (idx, (moe, latent)) in observed {
        if let Some(&block) = layers.get(idx) {
            block_is_moe[block] |= moe;
            is_latent |= latent;
        } else {
            has_mtp = true;
        }
    }

    let mut experts = None;
    if has_mtp {
        let key = MTP_EXPERT_COUNT;
        for value in root.get(key).into_iter().chain(root.get("text_config").and_then(|text| text.get(key))) {
            record_mtp_experts(&mut experts, value.as_u64().and_then(|n| usize::try_from(n).ok()), key)?;
        }
        for (idx, name, count) in routers {
            if idx.is_none_or(|idx| idx >= layers.len()) {
                record_mtp_experts(&mut experts, count, &name)?;
            }
        }
    }
    Ok(HfLayout { layers, block_is_moe, is_latent, mtp_experts: has_mtp.then(|| experts.unwrap_or(trunk_experts)) })
}

pub(super) fn patch_nested_moe(fields: &mut [(String, Json)], patch: impl FnOnce(&[(String, Json)]) -> Vec<(String, Json)>) {
    if let Some((_, moe)) = fields.iter_mut().find(|(k, _)| k == "moe")
        && let Some(fields) = moe.as_object()
    {
        *moe = Json::Object(patch(fields));
    }
}

pub(super) fn replace_gguf_uint(orig: &Value, new_val: usize) -> Result<Value> {
    let bad = || Error::Format(format!("reap-slice: cannot encode {new_val} in metadata tag {orig:?}"));
    Ok(match orig {
        Value::U8(_) => Value::U8(u8::try_from(new_val).map_err(|_| bad())?),
        Value::I8(_) => Value::I8(i8::try_from(new_val).map_err(|_| bad())?),
        Value::U16(_) => Value::U16(u16::try_from(new_val).map_err(|_| bad())?),
        Value::I16(_) => Value::I16(i16::try_from(new_val).map_err(|_| bad())?),
        Value::U32(_) => Value::U32(u32::try_from(new_val).map_err(|_| bad())?),
        Value::I32(_) => Value::I32(i32::try_from(new_val).map_err(|_| bad())?),
        Value::U64(_) => Value::U64(new_val as u64),
        Value::I64(_) => Value::I64(i64::try_from(new_val).map_err(|_| bad())?),
        Value::Array(arr) => {
            let next = match arr {
                ArrayValue::U32(v) => {
                    let nv = u32::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::U32(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                ArrayValue::I32(v) => {
                    let nv = i32::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::I32(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                ArrayValue::U64(v) => ArrayValue::U64(v.iter().map(|&x| if x == 0 { 0 } else { new_val as u64 }).collect()),
                ArrayValue::I64(v) => {
                    let nv = i64::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::I64(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                _ => return Err(bad()),
            };
            Value::Array(next)
        }
        _ => return Err(bad()),
    })
}
