//! Checked Engram token-map construction from the vocabulary and decoder in tokenizer.json.

#![forbid(unsafe_code)]

mod decoder;
#[cfg(test)]
mod tests;

use std::path::Path;

use reference::engram_vocab::{
    CompressedTokenMap, DEEPSEEK41_COMPRESSED_VOCAB_SIZE, DEEPSEEK41_RAW_VOCAB_SIZE,
    DEFAULT_MAX_RETAINED_KEY_BYTES,
};

use super::{MAX_VOCAB, byte_chars, fmt_err};
use crate::json::{self, Json};
use crate::{Error, Result};
use decoder::{decode_single_token, parse_decoder};

const _: () = assert!(MAX_VOCAB == reference::engram_vocab::MAX_VOCAB);

pub const MAX_DECODED_PIECE_BYTES: usize = 64 * 1024;
pub const MAX_TOTAL_DECODED_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_DECODER_STEPS: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EngramDecodeLimits {
    pub max_piece_bytes: usize,
    pub max_total_decoded_bytes: usize,
    pub max_retained_key_bytes: usize,
    pub max_decoder_steps: usize,
}

impl EngramDecodeLimits {
    pub const DEFAULT: Self = Self {
        max_piece_bytes: MAX_DECODED_PIECE_BYTES,
        max_total_decoded_bytes: MAX_TOTAL_DECODED_BYTES,
        max_retained_key_bytes: DEFAULT_MAX_RETAINED_KEY_BYTES,
        max_decoder_steps: MAX_DECODER_STEPS,
    };
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EngramTokenMapSpec {
    pub expected_raw_vocab_size: usize,
    pub expected_compressed_vocab_size: usize,
    pub pad_token_id: Option<u32>,
}

impl EngramTokenMapSpec {
    pub const fn deepseek41(pad_token_id: Option<u32>) -> Self {
        Self {
            expected_raw_vocab_size: DEEPSEEK41_RAW_VOCAB_SIZE,
            expected_compressed_vocab_size: DEEPSEEK41_COMPRESSED_VOCAB_SIZE,
            pad_token_id,
        }
    }
}

#[derive(Copy, Clone)]
struct VocabEntry<'a> {
    piece: &'a str,
    is_added: bool,
    is_special: bool,
}

fn parse_vocab_entries(
    root: &Json,
    expected: Option<usize>,
) -> Result<Vec<Option<VocabEntry<'_>>>> {
    let id_limit = expected.unwrap_or(MAX_VOCAB);
    if !(1..=MAX_VOCAB).contains(&id_limit) {
        return Err(fmt_err(format!(
            "Engram raw vocabulary size {id_limit} outside 1..={MAX_VOCAB}"
        )));
    }
    let vocab = root
        .get("model")
        .and_then(|model| model.get("vocab"))
        .ok_or_else(|| fmt_err("missing model.vocab"))?;
    let mut entries = Vec::new();
    match vocab {
        Json::Object(pieces) => {
            for (piece, value) in pieces {
                let id = parse_id(Some(value), id_limit, "model.vocab")?;
                insert_entry(
                    &mut entries,
                    id,
                    VocabEntry {
                        piece,
                        is_added: false,
                        is_special: false,
                    },
                )?;
            }
        }
        Json::Array(pieces) => {
            if pieces.len() > id_limit {
                return Err(fmt_err(format!(
                    "model.vocab length {} exceeds {id_limit}",
                    pieces.len()
                )));
            }
            entries.reserve_exact(pieces.len());
            for item in pieces {
                let Some([Json::String(piece), Json::Number(_)]) = item.as_array() else {
                    return Err(fmt_err("model.vocab array entry must be [piece, score]"));
                };
                entries.push(Some(VocabEntry {
                    piece,
                    is_added: false,
                    is_special: false,
                }));
            }
        }
        _ => return Err(fmt_err("model.vocab must be an object or array")),
    }
    if let Some(added) = root.get("added_tokens") {
        let added = added
            .as_array()
            .ok_or_else(|| fmt_err("added_tokens must be an array"))?;
        for token in added {
            let id = parse_id(token.get("id"), id_limit, "added_tokens")?;
            let piece = token
                .get("content")
                .and_then(Json::as_str)
                .ok_or_else(|| fmt_err("added_tokens content must be a string"))?;
            let is_special = token.get("special").map_or(Ok(false), |v| {
                v.as_bool()
                    .ok_or_else(|| fmt_err("added_tokens special must be a boolean"))
            })?;
            insert_entry(
                &mut entries,
                id,
                VocabEntry {
                    piece,
                    is_added: true,
                    is_special,
                },
            )?;
        }
    }
    if let Some(size) = expected {
        entries.resize(size, None);
    }
    Ok(entries)
}

fn parse_id(value: Option<&Json>, limit: usize, source: &str) -> Result<usize> {
    let id = value
        .and_then(Json::as_u64)
        .ok_or_else(|| fmt_err(format!("{source} token id must be a non-negative integer")))?;
    if id >= limit as u64 {
        return Err(fmt_err(format!(
            "{source} token id {id} exceeds valid range 0..{limit}"
        )));
    }
    Ok(id as usize)
}

fn insert_entry<'a>(
    entries: &mut Vec<Option<VocabEntry<'a>>>,
    id: usize,
    mut entry: VocabEntry<'a>,
) -> Result<()> {
    // Both explicit ID sources pass parse_id before growing this table.
    if id >= entries.len() {
        entries.resize(id + 1, None);
    }
    if let Some(existing) = entries[id] {
        if !entry.is_added || existing.piece != entry.piece {
            return Err(fmt_err(format!("conflicting pieces for token id {id}")));
        }
        entry.is_special |= existing.is_special;
    }
    entries[id] = Some(entry);
    Ok(())
}

/// Derive the map using default decoder and retained-key limits.
pub fn build_engram_token_map_from_json(
    root: &Json,
    expected_raw_vocab_size: Option<usize>,
) -> Result<CompressedTokenMap> {
    build_engram_token_map_from_json_with_limits(
        root,
        expected_raw_vocab_size,
        EngramDecodeLimits::DEFAULT,
    )
}

pub(crate) fn build_engram_token_map_from_json_with_limits(
    root: &Json,
    expected_raw_vocab_size: Option<usize>,
    limits: EngramDecodeLimits,
) -> Result<CompressedTokenMap> {
    let entries = parse_vocab_entries(root, expected_raw_vocab_size)?;
    let steps = parse_decoder(root.get("decoder"), limits.max_decoder_steps)?;
    let char_bytes = byte_chars()
        .into_iter()
        .enumerate()
        .map(|(b, c)| (c, b as u8))
        .collect();
    let mut remaining = limits.max_total_decoded_bytes;
    let decoded = entries.into_iter().map(|entry| {
        entry
            .map(|entry| {
                let decoded = decode_single_token(
                    entry,
                    &steps,
                    &char_bytes,
                    limits.max_piece_bytes,
                    &mut remaining,
                )?;
                Ok((entry.piece, decoded))
            })
            .transpose()
    });
    CompressedTokenMap::try_from_decoded_entries(decoded, limits.max_retained_key_bytes, fmt_err)
}

/// Derive and validate the declared dimensions and optional pad ID before masking.
pub fn build_engram_token_map_checked(
    root: &Json,
    spec: EngramTokenMapSpec,
    dead_raw_ids: &[u32],
) -> Result<CompressedTokenMap> {
    let map = build_engram_token_map_from_json(root, Some(spec.expected_raw_vocab_size))?;
    if map.compressed_vocab_size() != spec.expected_compressed_vocab_size {
        return Err(fmt_err(format!(
            "Engram compressed vocabulary size {}, expected {}",
            map.compressed_vocab_size(),
            spec.expected_compressed_vocab_size
        )));
    }
    if dead_raw_ids.is_empty() {
        if let Some(pad) = spec.pad_token_id {
            map.validate_pad_token_id(pad).map_err(fmt_err)?;
        }
        return Ok(map);
    }
    let pad = spec
        .pad_token_id
        .ok_or_else(|| fmt_err("Engram masking requires a pad token id"))?;
    map.with_dead_token_ids(dead_raw_ids, pad).map_err(fmt_err)
}

/// Read tokenizer.json and derive a map checked against a checkpoint specification.
pub fn build_engram_token_map_from_file(
    path: impl AsRef<Path>,
    spec: EngramTokenMapSpec,
    dead_raw_ids: &[u32],
) -> Result<CompressedTokenMap> {
    let path = path.as_ref();
    let bytes =
        std::fs::read(path).map_err(|err| Error::Io(format!("{}: {err}", path.display())))?;
    let root = json::parse_bytes(&bytes).map_err(fmt_err)?;
    build_engram_token_map_checked(&root, spec, dead_raw_ids)
}
