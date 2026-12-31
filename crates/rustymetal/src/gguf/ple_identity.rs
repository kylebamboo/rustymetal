//! JSON codec for [`crate::ple_store::PleIdentity`] (hosted under `gguf` so `ple_store`
//! exchanges its terminal `ple_store -> json` edge for `ple_store -> ple_ring` with `+0`
//! downward DAG path drift while preserving the public `PleIdentity::{to_json, from_json}` API).

#![deny(unsafe_code)]

use crate::json::Json;
use crate::ple_store::PleIdentity;
use crate::{Error, Result};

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
                Error::Format(
                    "session.json: ple_identity.shard_header_sha256 must be a string".into(),
                )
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
