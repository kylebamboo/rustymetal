//! Single-`R_dt` host low-rank (`AddLowRank` / `AddExpertLowRank`) update math, `f64` hex
//! encoding/decoding helpers, and `PleTable` resolution / `PleIdentity` inspection.

use super::mutate::{RawColumnBits, RawSliceBits};
use crate::json::Json;
use crate::nn::LlamaModel;
use crate::ple::PleTable;
use crate::ple_store::PleIdentity;
use crate::{Dtype, Error, Result};

/// Maximum rank `r` supported by `EditOp::AddLowRank` / `AddExpertLowRank` and `PackedTileCholesky`
/// `R_BLK`.
pub const MAX_LOW_RANK: usize = 32;

/// Maximum number of guard-accepted Regime-2 `K₁` vectors stored per target in `session.json`.
pub const MAX_COMMITTED_KEYS_PER_TARGET: usize = 4096;

/// Encode a single `f64` as a 16-character lowercase hex JSON string (`f64::to_bits()`).
pub fn encode_f64_hex(v: f64) -> Json {
    Json::String(format!("{:016x}", v.to_bits()))
}

/// Decode a 16-character lowercase hex JSON string to a finite `f64` (`-0.0` and subnormals
/// preserved 0-ULP; NaN/Inf and non-16-lowercase-hex rejected).
pub fn decode_f64_hex(v: &Json) -> Option<f64> {
    let s = v.as_str()?;
    if s.len() != 16 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let bits = u64::from_str_radix(s, 16).ok()?;
    let val = f64::from_bits(bits);
    val.is_finite().then_some(val)
}

pub(crate) fn encode_f64_hex_array(vals: &[f64]) -> Json {
    Json::Array(vals.iter().map(|&x| encode_f64_hex(x)).collect())
}

pub(crate) fn decode_f64_hex_array(arr: &[Json], label: &str) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = decode_f64_hex(v).ok_or_else(|| {
            Error::Format(format!(
                "{label}: expected 16-char lowercase hex finite f64"
            ))
        })?;
        out.push(f);
    }
    Ok(out)
}

/// Validate `cols`, `rank`, `u_f64`, and `v_f64` dimensions and finiteness for `AddLowRank` /
/// `AddExpertLowRank`. Returns `cols_len` (`cols.map_or(in_features, Vec::len)`).
pub(crate) fn validate_low_rank_factors(
    rows: usize,
    in_features: usize,
    cols: Option<&[u32]>,
    rank: usize,
    u_f64: &[f64],
    v_f64: &[f64],
) -> Result<usize> {
    if rank == 0 || rank > MAX_LOW_RANK {
        return Err(Error::InvalidArgument(format!(
            "wsp-nullspace: rank r={rank} must be in 1..={MAX_LOW_RANK}"
        )));
    }
    let cols_len = match cols {
        Some(c) => {
            if c.is_empty() {
                return Err(Error::InvalidArgument("cols must be non-empty".into()));
            }
            let mut prev: Option<u32> = None;
            for &col in c {
                if (col as usize) >= in_features {
                    return Err(Error::InvalidArgument(format!(
                        "column {col} out of range for in_features = {in_features}"
                    )));
                }
                if let Some(p) = prev
                    && col <= p
                {
                    return Err(Error::InvalidArgument(format!(
                        "AddLowRank cols must be strictly ascending without duplicates (got {p} then {col})"
                    )));
                }
                prev = Some(col);
            }
            c.len()
        }
        None => in_features,
    };
    let exp_u = rows
        .checked_mul(rank)
        .ok_or_else(|| Error::InvalidArgument("AddLowRank rows * rank overflow".into()))?;
    let exp_v = cols_len
        .checked_mul(rank)
        .ok_or_else(|| Error::InvalidArgument("AddLowRank cols * rank overflow".into()))?;
    if u_f64.len() != exp_u {
        return Err(Error::InvalidArgument(format!(
            "AddLowRank u_f64 len {} != rows * rank ({exp_u})",
            u_f64.len()
        )));
    }
    if v_f64.len() != exp_v {
        return Err(Error::InvalidArgument(format!(
            "AddLowRank v_f64 len {} != cols * rank ({exp_v})",
            v_f64.len()
        )));
    }
    if u_f64.iter().any(|x| !x.is_finite()) || v_f64.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidArgument(
            "AddLowRank u_f64 and v_f64 must be finite".into(),
        ));
    }
    Ok(cols_len)
}

#[inline]
fn single_rdt_add(dt: Dtype, orig_bits: u32, delta_f64: f64) -> Result<u32> {
    if !delta_f64.is_finite() {
        return Err(Error::Format(format!(
            "AddLowRank: non-finite delta ({delta_f64}) during writeback"
        )));
    }
    let w_old = dt.load(orig_bits);
    let w_new_f64 = f64::from(w_old) + delta_f64;
    if !w_new_f64.is_finite() {
        return Err(Error::Format(format!(
            "AddLowRank: non-finite updated weight ({w_new_f64}) during writeback"
        )));
    }
    let w_f32 = w_new_f64 as f32;
    if !w_f32.is_finite() {
        return Err(Error::Format(format!(
            "AddLowRank: non-finite f32 cast ({w_f32}) during writeback"
        )));
    }
    let stored = dt.store(w_f32);
    let reloaded = dt.load(stored);
    if !reloaded.is_finite() {
        return Err(Error::Format(format!(
            "AddLowRank: non-finite {dt:?} reload ({reloaded}) during writeback"
        )));
    }
    Ok(stored)
}

/// Exact single-`R_dt` host update for one column `p` of a column-sparse `AddLowRank`:
/// `ΔW[m, j] = Σ_{a=0..rank} U[m * rank + a] * V[p * rank + a]` in plain IEEE-754 `f64`, then
/// one `(f64::from(w) + ΔW) as f32` -> one `Dtype::store`.
pub(crate) fn compute_low_rank_col(
    dt: Dtype,
    orig: &RawColumnBits,
    u_f64: &[f64],
    v_row: &[f64],
    rank: usize,
) -> Result<RawColumnBits> {
    match orig {
        RawColumnBits::U32(words) => {
            let mut out = Vec::with_capacity(words.len());
            for (m, &b) in words.iter().enumerate() {
                let u_row = &u_f64[m * rank..(m + 1) * rank];
                let mut delta = 0.0_f64;
                for a in 0..rank {
                    delta += u_row[a] * v_row[a];
                }
                out.push(single_rdt_add(dt, b, delta)?);
            }
            Ok(RawColumnBits::U32(out))
        }
        RawColumnBits::U16(words) => {
            let mut out = Vec::with_capacity(words.len());
            for (m, &b) in words.iter().enumerate() {
                let u_row = &u_f64[m * rank..(m + 1) * rank];
                let mut delta = 0.0_f64;
                for a in 0..rank {
                    delta += u_row[a] * v_row[a];
                }
                out.push(single_rdt_add(dt, u32::from(b), delta)? as u16);
            }
            Ok(RawColumnBits::U16(out))
        }
    }
}

/// Exact single-`R_dt` host update for a full-width `cols: None` `AddLowRank` (`--dense-nullspace`).
pub(crate) fn compute_low_rank_slice(
    dt: Dtype,
    orig: &RawSliceBits,
    rows: usize,
    in_features: usize,
    u_f64: &[f64],
    v_f64: &[f64],
    rank: usize,
) -> Result<RawSliceBits> {
    match orig {
        RawSliceBits::U32(words) => {
            let mut out = Vec::with_capacity(words.len());
            for m in 0..rows {
                let u_row = &u_f64[m * rank..(m + 1) * rank];
                let w_row = &words[m * in_features..(m + 1) * in_features];
                for (j, &b) in w_row.iter().enumerate() {
                    let v_row = &v_f64[j * rank..(j + 1) * rank];
                    let mut delta = 0.0_f64;
                    for a in 0..rank {
                        delta += u_row[a] * v_row[a];
                    }
                    out.push(single_rdt_add(dt, b, delta)?);
                }
            }
            Ok(RawSliceBits::U32(out))
        }
        RawSliceBits::U16(words) => {
            let mut out = Vec::with_capacity(words.len());
            for m in 0..rows {
                let u_row = &u_f64[m * rank..(m + 1) * rank];
                let w_row = &words[m * in_features..(m + 1) * in_features];
                for (j, &b) in w_row.iter().enumerate() {
                    let v_row = &v_f64[j * rank..(j + 1) * rank];
                    let mut delta = 0.0_f64;
                    for a in 0..rank {
                        delta += u_row[a] * v_row[a];
                    }
                    out.push(single_rdt_add(dt, u32::from(b), delta)? as u16);
                }
            }
            Ok(RawSliceBits::U16(out))
        }
    }
}

/// Resolve the model's [`PleTable`] (Qwen4 or Gemma 4) for `table_id`, refusing models with no PLE
/// table using the pinned refusal string.
pub fn resolve_ple_table(model: &LlamaModel, table_id: u16) -> Result<&PleTable> {
    if table_id != 0 {
        return Err(Error::InvalidArgument(format!(
            "wsp-ple: unknown table_id {table_id}; expected 0"
        )));
    }
    if let Some(q4) = &model.qwen4
        && let Some(tbl) = &q4.ple_table
    {
        return Ok(tbl);
    }
    if let Some(g4) = &model.gemma4
        && let Some(ple) = &g4.ple
    {
        return Ok(&ple.table);
    }
    Err(Error::Unsupported(
        "wsp-ple: model has no PLE table; --ple-damp is refused".into(),
    ))
}

/// Build the deterministic [`PleIdentity`] of `model` when a PLE table with a shard header digest
/// is attached.
pub fn ple_identity_of_model(model: &LlamaModel) -> Option<PleIdentity> {
    if let Some(q4) = &model.qwen4
        && let Some(tbl) = &q4.ple_table
    {
        let sha = tbl.shard_header_sha256()?.to_string();
        let (ngram_size, heads_per_ngram) = q4
            .config
            .ple
            .as_ref()
            .map_or((0, 0), |c| (c.ngram_size, c.heads_per_ngram));
        return Some(PleIdentity {
            shard_header_sha256: sha,
            table_id: 0,
            rows: tbl.rows(),
            cols: tbl.cols(),
            format: tbl.format_ggml_name(),
            ngram_size,
            heads_per_ngram,
        });
    }
    if let Some(g4) = &model.gemma4
        && let Some(ple) = &g4.ple
    {
        let sha = ple.table.shard_header_sha256()?.to_string();
        return Some(PleIdentity {
            shard_header_sha256: sha,
            table_id: 0,
            rows: ple.table.rows(),
            cols: ple.table.cols(),
            format: ple.table.format_ggml_name().to_string(),
            ngram_size: 1,
            heads_per_ngram: 1,
        });
    }
    None
}
