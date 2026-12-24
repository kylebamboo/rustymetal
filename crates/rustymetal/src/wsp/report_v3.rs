//! `edits.json` (`schema_version: 3`) serialization, parsing, and canonical hashing helpers for
//! `AddLowRank`, `AddExpertLowRank`, and `DampPleRows` ops (split out of `report.rs` to keep
//! files below the single-read size cap).

use super::low_rank::{decode_f64_hex_array, encode_f64_hex_array};
use super::ops::{ColumnTarget, EditOp, ExpertTarget};
use crate::json::Json;
use crate::sha256::Sha256;
use crate::{Error, Result};

pub(crate) fn push_v3_op_fields(fields: &mut Vec<(String, Json)>, op: &EditOp) -> bool {
    match op {
        EditOp::AddLowRank { cols, rank, u_f64, v_f64, .. } => {
            if let Some((_, cols_val)) = fields.iter_mut().find(|(k, _)| k == "cols") {
                *cols_val = match cols {
                    Some(c) => Json::Array(c.iter().map(|&x| Json::from_u64(u64::from(x))).collect()),
                    None => Json::Null,
                };
            }
            fields.push(("rank".into(), Json::from_u64(*rank as u64)));
            fields.push(("u_f64_bits_hex".into(), encode_f64_hex_array(u_f64)));
            fields.push(("v_f64_bits_hex".into(), encode_f64_hex_array(v_f64)));
            true
        }
        EditOp::AddExpertLowRank { expert, cols, rank, u_f64, v_f64, .. } => {
            if let Some((_, cols_val)) = fields.iter_mut().find(|(k, _)| k == "cols") {
                *cols_val = match cols {
                    Some(c) => Json::Array(c.iter().map(|&x| Json::from_u64(u64::from(x))).collect()),
                    None => Json::Null,
                };
            }
            fields.push(("expert".into(), Json::from_u64(*expert as u64)));
            fields.push(("rank".into(), Json::from_u64(*rank as u64)));
            fields.push(("u_f64_bits_hex".into(), encode_f64_hex_array(u_f64)));
            fields.push(("v_f64_bits_hex".into(), encode_f64_hex_array(v_f64)));
            true
        }
        EditOp::DampPleRows { table_id, rows, scale_f32_bits, ple_shard_sha256 } => {
            fields.push(("table_id".into(), Json::from_u64(u64::from(*table_id))));
            fields.push(("rows".into(), Json::Array(rows.iter().map(|&r| Json::from_u64(r)).collect())));
            fields.push(("scale_f32_bits".into(), Json::from_u64(u64::from(*scale_f32_bits))));
            fields.push(("ple_shard_sha256".into(), Json::String(ple_shard_sha256.clone())));
            true
        }
        _ => false,
    }
}

fn feed_opt_cols(h: &mut Sha256, cols: Option<&[u32]>) {
    match cols {
        Some(c) => {
            h.update(&[1]);
            h.update_u64_le(c.len() as u64);
            for &col in c {
                h.update_u32_le(col);
            }
        }
        None => h.update(&[0]),
    }
}

fn feed_f64_bits(h: &mut Sha256, vals: &[f64]) {
    h.update_u64_le(vals.len() as u64);
    for &v in vals {
        h.update_u64_le(v.to_bits());
    }
}

pub(crate) fn hash_v3_op(h: &mut Sha256, op: &EditOp) -> bool {
    match op {
        EditOp::AddLowRank { layer, target, cols, rank, u_f64, v_f64 } => {
            let code: u8 = match target {
                ColumnTarget::AttnOut => 0,
                ColumnTarget::DenseMlp => 1,
                ColumnTarget::SharedExpert => 2,
                ColumnTarget::LinearAttnOut => 3,
            };
            h.update(&[9]);
            h.update_u64_le(*layer as u64);
            h.update(&[code]);
            feed_opt_cols(h, cols.as_deref());
            h.update_u64_le(*rank as u64);
            feed_f64_bits(h, u_f64);
            feed_f64_bits(h, v_f64);
            true
        }
        EditOp::AddExpertLowRank { layer, target, expert, cols, rank, u_f64, v_f64 } => {
            let code: u8 = match target {
                ExpertTarget::MoeDown => 0,
                ExpertTarget::Gemma4MoeDown => 1,
            };
            h.update(&[10]);
            h.update_u64_le(*layer as u64);
            h.update(&[code]);
            h.update_u64_le(*expert as u64);
            feed_opt_cols(h, cols.as_deref());
            h.update_u64_le(*rank as u64);
            feed_f64_bits(h, u_f64);
            feed_f64_bits(h, v_f64);
            true
        }
        EditOp::DampPleRows { table_id, rows, scale_f32_bits, ple_shard_sha256 } => {
            h.update(&[11]);
            h.update_u32_le(u32::from(*table_id));
            h.update_u64_le(rows.len() as u64);
            for &r in rows {
                h.update_u64_le(r);
            }
            h.update_u32_le(*scale_f32_bits);
            h.update_len_prefixed(ple_shard_sha256.as_bytes());
            true
        }
        _ => false,
    }
}

fn parse_opt_u32_cols(item: &Json, label: &str, i: usize) -> Result<Option<Vec<u32>>> {
    match item.get("cols") {
        None | Some(Json::Null) => Ok(None),
        Some(cv) => {
            let arr = cv.as_array().ok_or_else(|| {
                Error::InvalidArgument(format!("{label} ops[{i}]: field cols must be an array or null"))
            })?;
            let mut v = Vec::with_capacity(arr.len());
            for e in arr {
                let c = e.as_u64().and_then(|u| u32::try_from(u).ok()).ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: cols entries must be u32"))
                })?;
                v.push(c);
            }
            Ok(Some(v))
        }
    }
}

fn parse_uv_factors(item: &Json, label: &str, i: usize) -> Result<(usize, Vec<f64>, Vec<f64>)> {
    let req = |field: &str| -> Result<&Json> {
        item.get(field).filter(|v| !v.is_null()).ok_or_else(|| {
            Error::InvalidArgument(format!("{label} ops[{i}]: missing field {field}"))
        })
    };
    let rank = req("rank")?
        .as_u64()
        .and_then(|u| usize::try_from(u).ok())
        .ok_or_else(|| {
            Error::InvalidArgument(format!("{label} ops[{i}]: field rank must be a non-negative integer"))
        })?;
    let u_arr = req("u_f64_bits_hex")?.as_array().ok_or_else(|| {
        Error::Format(format!("{label} ops[{i}]: u_f64_bits_hex must be an array"))
    })?;
    let v_arr = req("v_f64_bits_hex")?.as_array().ok_or_else(|| {
        Error::Format(format!("{label} ops[{i}]: v_f64_bits_hex must be an array"))
    })?;
    let u_f64 = decode_f64_hex_array(u_arr, &format!("{label} ops[{i}] u_f64_bits_hex"))?;
    let v_f64 = decode_f64_hex_array(v_arr, &format!("{label} ops[{i}] v_f64_bits_hex"))?;
    Ok((rank, u_f64, v_f64))
}

pub(crate) fn parse_v3_op(
    op_kind: &str,
    item: &Json,
    layer: usize,
    label: &str,
    i: usize,
    req_col_target: &dyn Fn() -> Result<ColumnTarget>,
    req_exp_target: &dyn Fn() -> Result<ExpertTarget>,
) -> Result<EditOp> {
    match op_kind {
        "add_low_rank" => {
            let cols = parse_opt_u32_cols(item, label, i)?;
            let (rank, u_f64, v_f64) = parse_uv_factors(item, label, i)?;
            Ok(EditOp::AddLowRank { layer, target: req_col_target()?, cols, rank, u_f64, v_f64 })
        }
        "add_expert_low_rank" => {
            let cols = parse_opt_u32_cols(item, label, i)?;
            let (rank, u_f64, v_f64) = parse_uv_factors(item, label, i)?;
            let expert = item
                .get("expert")
                .and_then(Json::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{label} ops[{i}]: field expert must be a non-negative integer"
                    ))
                })?;
            Ok(EditOp::AddExpertLowRank {
                layer,
                target: req_exp_target()?,
                expert,
                cols,
                rank,
                u_f64,
                v_f64,
            })
        }
        "damp_ple_rows" => {
            let req = |field: &str| -> Result<&Json> {
                item.get(field).filter(|v| !v.is_null()).ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: missing field {field}"))
                })
            };
            let table_id = req("table_id")?
                .as_u64()
                .and_then(|u| u16::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: field table_id must be a u16"))
                })?;
            let rows = req("rows")?
                .as_array()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("{label} ops[{i}]: field rows must be an array"))
                })?
                .iter()
                .map(|v| {
                    v.as_u64().ok_or_else(|| {
                        Error::InvalidArgument(format!("{label} ops[{i}]: rows entries must be u64"))
                    })
                })
                .collect::<Result<Vec<u64>>>()?;
            let scale_f32_bits = req("scale_f32_bits")?
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{label} ops[{i}]: field scale_f32_bits must be a u32"
                    ))
                })?;
            let ple_shard_sha256 = req("ple_shard_sha256")?
                .as_str()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "{label} ops[{i}]: field ple_shard_sha256 must be a string"
                    ))
                })?
                .to_string();
            Ok(EditOp::DampPleRows { table_id, rows, scale_f32_bits, ple_shard_sha256 })
        }
        _ => unreachable!(),
    }
}
