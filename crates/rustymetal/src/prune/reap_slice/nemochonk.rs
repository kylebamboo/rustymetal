//! NemoChonk trunk geometry and expert-count metadata for REAP slicing.

use super::{gguf_usize_or_first, parse_blk_prefix};
use crate::gguf::{ArrayValue, Gguf, Value};
use crate::json::Json;
use crate::{Error, Result};

/// The preserved draft may already have more experts than the trunk on a second REAP pass.
pub(super) fn nemochonk_mtp_experts(g: &Gguf, trunk_blocks: usize, trunk_experts: usize) -> Result<Option<usize>> {
    let mut present = false;
    let mut experts = g.get("nemochonk.mtp.expert_count").and_then(gguf_usize_or_first);
    for t in g.tensors() {
        if let Some((b, tail)) = parse_blk_prefix(&t.name) && b >= trunk_blocks {
            present = true;
            let tail = tail.strip_prefix("nextn.").unwrap_or(tail);
            if matches!(tail, "ffn_up_exps.weight" | "ffn_down_exps.weight") && let [_, _, e] = t.dims[..] {
                if e == 0 || experts.is_some_and(|n| n != e) {
                    return Err(Error::Format(format!("reap-slice: inconsistent NemoChonk MTP expert count in {:?}", t.name)));
                }
                experts = Some(e);
            }
        }
    }
    Ok(present.then(|| experts.unwrap_or(trunk_experts)))
}

pub(super) fn hf_layers(config: &Json, declared: Option<usize>) -> Result<(usize, Option<Vec<usize>>)> {
    let Some(pattern) = config.get("hybrid_layer_pattern").and_then(Json::as_str) else {
        let count = declared.unwrap_or(0);
        return Ok((count, Some((0..count).collect())));
    };
    // Native HF checkpoints index the mixer and FFN separately. Each FFN belongs to the
    // preceding mixer. Configs declaring the logical count can use one index per block.
    let (mixers, mapped) = crate::hf_to_gguf::nemochonk::hf_layer_to_block(pattern)?;
    let layers = if declared == Some(mixers) { (0..mixers).collect() } else { mapped };
    Ok((mixers, Some(layers)))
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
