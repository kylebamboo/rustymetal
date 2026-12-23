//! Copy-on-Read host PLE damping overlay helpers, format guards, and deterministic shard header
//! identity (`docs/FP_CONTRACT_WSP.md` §12.4).

#![deny(unsafe_code)]

use crate::json::Json;
use crate::offload::OffloadWeightFormat;
use crate::ple_store::cache_2q::RowKey;
use crate::sha256::Sha256;
use crate::{Dtype, Error, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Maximum number of distinct `(table_id, row_idx)` entries in a live `PleTable` host overlay.
pub const MAX_PLE_OVERLAY_ROWS: usize = 65_536;

/// Domain tag for deterministic header-only PLE shard SHA-256 identity.
const PLE_SHARD_HDR_DOMAIN: &[u8] = b"rustymetal-wsp-ple-hdr-v1\0";

/// Maximum GGUF header prefix hashed for `PleIdentity::shard_header_sha256` (`64 MiB`).
const MAX_PLE_HEADER_HASH_BYTES: u64 = 64 * 1024 * 1024;

/// Canonical uppercase GGML type name for an [`OffloadWeightFormat`].
pub fn offload_format_ggml_name(fmt: OffloadWeightFormat) -> String {
    match fmt {
        OffloadWeightFormat::Dense(Dtype::F32) => "F32".into(),
        OffloadWeightFormat::Dense(Dtype::F16) => "F16".into(),
        OffloadWeightFormat::Dense(Dtype::BF16) => "BF16".into(),
        OffloadWeightFormat::Dense(Dtype::U32) => "U32".into(),
        OffloadWeightFormat::F8E4M3 => "F8_E4M3".into(),
        OffloadWeightFormat::Gguf(g) => g.name().to_ascii_uppercase(),
    }
}

/// True iff `fmt` is dense floating point (`F32` / `F16` / `BF16`).
pub const fn offload_format_is_dense_float(fmt: OffloadWeightFormat) -> bool {
    matches!(
        fmt,
        OffloadWeightFormat::Dense(Dtype::F32 | Dtype::F16 | Dtype::BF16)
    )
}

/// Validate `--ple-damp` against finite `[0, 1]` bounds and quantised PLE refusal rules.
pub fn validate_ple_damp(damp: f32, is_dense_float: bool, ggml_name: &str) -> Result<()> {
    if !damp.is_finite() || !(0.0..=1.0).contains(&damp) {
        return Err(Error::InvalidArgument(format!(
            "wsp-ple: --ple-damp must be finite and in [0, 1], got {damp}"
        )));
    }
    if damp > 0.0 && damp < 1.0 && !is_dense_float {
        return Err(Error::Unsupported(format!(
            "wsp-ple: fractional damp {damp} is refused on quantised PLE ggml type {ggml_name}; only --ple-damp 0 is legal"
        )));
    }
    Ok(())
}

/// Validate sorted, unique `rows` against `table_rows` and the `MAX_PLE_OVERLAY_ROWS` cap, then
/// apply `scale` into `overlay` returning the previous overlay state for LIFO rollback.
pub fn apply_overlay_entries(
    overlay: &mut BTreeMap<RowKey, f32>,
    table_id: u16,
    table_rows: usize,
    rows: &[u64],
    scale: f32,
    is_dense_float: bool,
    ggml_name: &str,
) -> Result<Vec<(RowKey, Option<f32>)>> {
    validate_ple_damp(scale, is_dense_float, ggml_name)?;
    let mut prev_r: Option<u64> = None;
    let mut new_keys = 0usize;
    for &r in rows {
        if r >= table_rows as u64 {
            return Err(Error::InvalidArgument(format!(
                "wsp-ple: row {r} out of range for table_id {table_id} ({table_rows} rows)"
            )));
        }
        if let Some(p) = prev_r
            && r <= p
        {
            return Err(Error::InvalidArgument(format!(
                "wsp-ple: rows must be strictly ascending without duplicates (got {p} then {r})"
            )));
        }
        prev_r = Some(r);
        let rk = RowKey { table_id, row_idx: r };
        if scale < 1.0 && !overlay.contains_key(&rk) {
            new_keys += 1;
        }
    }
    if scale == 1.0 || rows.is_empty() {
        return Ok(Vec::new());
    }
    let final_len = overlay.len().saturating_add(new_keys);
    if final_len > MAX_PLE_OVERLAY_ROWS {
        return Err(Error::InvalidArgument(format!(
            "wsp-ple: overlay rows {final_len} > {MAX_PLE_OVERLAY_ROWS}"
        )));
    }
    let mut undo = Vec::with_capacity(rows.len());
    for &r in rows {
        let rk = RowKey { table_id, row_idx: r };
        let old = overlay.get(&rk).copied();
        undo.push((rk, old));
        let next = if scale == 0.0 {
            0.0_f32
        } else if let Some(prev_scale) = old {
            if prev_scale == 0.0 {
                0.0_f32
            } else {
                reference::ops::mul(prev_scale, scale)
            }
        } else {
            scale
        };
        overlay.insert(rk, next);
    }
    Ok(undo)
}

/// Restore previous overlay entries in reverse (LIFO) order.
pub fn restore_overlay_entries(
    overlay: &mut BTreeMap<RowKey, f32>,
    prev: &[(RowKey, Option<f32>)],
) {
    for &(rk, old) in prev.iter().rev() {
        match old {
            Some(v) => {
                overlay.insert(rk, v);
            }
            None => {
                overlay.remove(&rk);
            }
        }
    }
}

/// Header-only SHA-256 of an external PLE shard file (hashes up to `data_offset` capped at
/// `64 MiB` plus file length; never reads the multi-GB table body).
pub fn hash_ple_shard_header(path: &Path, data_offset: u64) -> Result<String> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut file = File::open(path).map_err(io)?;
    let md = file.metadata().map_err(io)?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "{}: expected a regular PLE shard file",
            path.display()
        )));
    }
    let hdr_bytes = data_offset.min(md.len()).min(MAX_PLE_HEADER_HASH_BYTES);
    let mut h = Sha256::new();
    h.update(PLE_SHARD_HDR_DOMAIN);
    h.update_u64_le(md.len());
    h.update_u64_le(data_offset);
    let mut buf = vec![0u8; 65536];
    let mut rem = hdr_bytes;
    while rem > 0 {
        let want = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..want]).map_err(io)?;
        h.update(&buf[..want]);
        rem -= want as u64;
    }
    Ok(h.finalize_hex())
}

/// Deterministic PLE table identity recorded in `session.json` (`ple_identity`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleIdentity {
    pub shard_header_sha256: String,
    pub table_id: u16,
    pub rows: usize,
    pub cols: usize,
    pub format: String,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
}

impl PleIdentity {
    pub fn to_json(&self) -> Json {
        Json::Object(vec![
            (
                "shard_header_sha256".into(),
                Json::String(self.shard_header_sha256.clone()),
            ),
            ("table_id".into(), Json::from_u64(u64::from(self.table_id))),
            ("rows".into(), Json::from_u64(self.rows as u64)),
            ("cols".into(), Json::from_u64(self.cols as u64)),
            ("format".into(), Json::String(self.format.clone())),
            ("ngram_size".into(), Json::from_u64(self.ngram_size as u64)),
            (
                "heads_per_ngram".into(),
                Json::from_u64(self.heads_per_ngram as u64),
            ),
        ])
    }

    pub fn from_json(v: &Json) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| Error::Format("session.json: ple_identity must be an object".into()))?;
        let get = |k: &str| -> Result<&Json> {
            obj.iter()
                .rfind(|(key, _)| key == k)
                .map(|(_, val)| val)
                .ok_or_else(|| {
                    Error::Format(format!("session.json: ple_identity missing field {k}"))
                })
        };
        let shard_header_sha256 = get("shard_header_sha256")?
            .as_str()
            .ok_or_else(|| {
                Error::Format("session.json: ple_identity.shard_header_sha256 must be a string".into())
            })?
            .to_string();
        if shard_header_sha256.len() != 64
            || !shard_header_sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(Error::Format(
                "session.json: ple_identity.shard_header_sha256 must be 64-char lowercase hex"
                    .into(),
            ));
        }
        let table_id = get("table_id")?
            .as_u64()
            .and_then(|u| u16::try_from(u).ok())
            .ok_or_else(|| {
                Error::Format("session.json: ple_identity.table_id must be a u16".into())
            })?;
        let req_usize = |k: &str| -> Result<usize> {
            get(k)?
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| {
                    Error::Format(format!(
                        "session.json: ple_identity.{k} must be a non-negative integer"
                    ))
                })
        };
        let rows = req_usize("rows")?;
        let cols = req_usize("cols")?;
        let format = get("format")?
            .as_str()
            .ok_or_else(|| Error::Format("session.json: ple_identity.format must be a string".into()))?
            .to_string();
        let ngram_size = req_usize("ngram_size")?;
        let heads_per_ngram = req_usize("heads_per_ngram")?;
        Ok(Self {
            shard_header_sha256,
            table_id,
            rows,
            cols,
            format,
            ngram_size,
            heads_per_ngram,
        })
    }
}
