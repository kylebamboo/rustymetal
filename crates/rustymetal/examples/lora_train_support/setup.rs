//! Dataset encoding, layer parsing, and routed-expert selection helpers for `lora-train`.

use rustymetal::dpo::chat::{ChatDelimiters, LoraRow, parse_lora_jsonl};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Error, Result};
use std::path::Path;

const BUILTIN: [(&str, &str); 3] = [
    ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
    ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ("Who built the first bit-exact runtime?", "It was built one reference op at a time."),
];

pub(super) fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("empty entry in --layers {spec:?}"));
        }
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a.trim().parse().map_err(|_| format!("invalid layer start {a:?}"))?;
            let hi: usize = b.trim().parse().map_err(|_| format!("invalid layer end {b:?}"))?;
            if lo >= hi {
                return Err(format!("empty layer range {p:?}"));
            }
            if hi > num_layers {
                return Err(format!("layer range {p:?} exceeds model's {num_layers} layers"));
            }
            for i in lo..hi {
                if seen.insert(i) {
                    out.push(i);
                }
            }
        } else {
            let i: usize = p.parse().map_err(|_| format!("invalid layer index {p:?}"))?;
            if i >= num_layers {
                return Err(format!("layer index {i} >= model's {num_layers} layers"));
            }
            if seen.insert(i) {
                out.push(i);
            }
        }
    }
    Ok(out)
}

pub(super) type EncodedDataset = (Vec<(Vec<u32>, Vec<bool>)>, ChatDelimiters);

pub(super) fn encode_dataset(
    tok: &Tokenizer,
    data: &Option<String>,
    raw_mode: bool,
    no_append_eos: bool,
) -> Result<EncodedDataset> {
    let (source, rows): (&str, Vec<LoraRow>) = match data {
        None => (
            "<builtin>",
            BUILTIN
                .iter()
                .map(|(p, r)| LoraRow {
                    prompt: (*p).to_string(),
                    response: (*r).to_string(),
                    append_eos: None,
                })
                .collect(),
        ),
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| Error::Io(format!("{f}: {e}")))?;
            (f.as_str(), parse_lora_jsonl(&text, f)?)
        }
    };
    let delim = if raw_mode { ChatDelimiters::raw() } else { ChatDelimiters::detect(tok)? };
    let examples = rows
        .iter()
        .enumerate()
        .map(|(idx, row)| delim.encode_lora_row(tok, row, !no_append_eos, source, idx + 1))
        .collect::<Result<Vec<_>>>()?;
    Ok((examples, delim))
}

pub(super) fn pad_token_id(tok: &Tokenizer, vocab_size: usize) -> u32 {
    ["<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<｜end▁of▁sentence｜>"]
        .iter()
        .find_map(|t| tok.token_to_id(t))
        .filter(|&id| (id as usize) < vocab_size)
        .unwrap_or(0)
}

pub(crate) enum ExpertSelection {
    Indices(Vec<std::ops::RangeInclusive<usize>>),
    Mask { count: usize, selected: Vec<usize> },
}

pub(crate) fn parse_expert_selection(indices: Option<&str>, mask: Option<&str>) -> Result<Option<ExpertSelection>> {
    if let Some(spec) = indices {
        let index = |s: &str| s.trim().parse::<usize>().map_err(|_| {
            Error::InvalidArgument(format!("lora-train: --experts invalid expert index {s:?}"))
        });
        let ranges = spec.split(',').map(|item| {
            if let Some((start, end)) = item.split_once("..") {
                let (start, end) = (index(start)?, index(end)?);
                if start >= end {
                    return Err(Error::InvalidArgument(format!("lora-train: --experts empty expert range {item:?}")));
                }
                Ok(start..=end - 1)
            } else {
                let i = index(item)?;
                Ok(i..=i)
            }
        }).collect::<Result<Vec<_>>>()?;
        return Ok(Some(ExpertSelection::Indices(ranges)));
    }
    let Some(path) = mask else { return Ok(None); };
    let invalid_file = |e| Error::InvalidArgument(format!("lora-train: --expert-mask {path:?}: {e}"));
    let raw = rustymetal::wsp::read_bounded_file(Path::new(path), 1 << 20).map_err(invalid_file)?;
    let json = rustymetal::json::parse_bytes(&raw).map_err(|e| invalid_file(e.into()))?;
    let invalid = || Error::InvalidArgument(
        "lora-train: --expert-mask requires a JSON array of binary integers with at least one selected expert".into(),
    );
    let values = json.as_array().ok_or_else(invalid)?;
    let mut selected = Vec::new();
    for (i, value) in values.iter().enumerate() {
        match value.as_u64() {
            Some(0) => {}
            Some(1) => selected.push(i),
            _ => return Err(invalid()),
        }
    }
    if selected.is_empty() { return Err(invalid()); }
    Ok(Some(ExpertSelection::Mask { count: values.len(), selected }))
}

impl ExpertSelection {
    pub(super) fn resolve(self, count: usize) -> Result<Vec<usize>> {
        match self {
            Self::Indices(ranges) => {
                if let Some(range) = ranges.iter().find(|r| *r.end() >= count) {
                    return Err(Error::InvalidArgument(format!(
                        "lora-train: --experts expert index {} out of range for {count} experts", range.end(),
                    )));
                }
                let mut seen = std::collections::HashSet::new();
                Ok(ranges.into_iter().flatten().filter(|&i| seen.insert(i)).collect())
            }
            Self::Mask { count: present, selected } if present == count => Ok(selected),
            Self::Mask { count: present, .. } => Err(Error::InvalidArgument(format!(
                "lora-train: --expert-mask has {present} entries for {count} experts",
            ))),
        }
    }
}
