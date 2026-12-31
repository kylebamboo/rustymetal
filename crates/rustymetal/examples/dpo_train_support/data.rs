//! Pre-mapping JSONL parsing and tokenizer alignment for preference training.

use super::{objective_args::cli_error, setup::BUILTIN_PREFS};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::{PreferenceLossKind, PreferencePair, WeightedPreferencePair, weights_sha256};
use rustymetal::json::{self, Json};
use rustymetal::lora::train_probe::headers::{gguf_train_head_vocab, inspect_hf_train_head_vocab};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Error, Result};
use std::path::Path;

struct Row {
    text: [String; 3],
    line: usize,
    weights: Option<[Vec<f32>; 2]>,
}

pub(super) struct PreferenceData {
    pub(super) pairs: Vec<PreferencePair>,
    pub(super) weighted: Option<Vec<WeightedPreferencePair>>,
    pub(super) delim: ChatDelimiters,
    pub(super) pad_candidate: Option<u32>,
    pub(super) stop_ids: Option<Vec<u32>>,
}

fn bad_data(source: &str, line: usize, reason: impl std::fmt::Display) -> Error {
    cli_error(format!(
        "invalid preference data at {source}:{line}: {reason}"
    ))
}

fn weights(j: &Json, side: &str, key: &str, ordinal: usize) -> Result<Vec<f32>> {
    let bad = || cli_error(format!("invalid token weights for pair {ordinal}, {side}"));
    j.get(key)
        .and_then(Json::as_array)
        .ok_or_else(bad)?
        .iter()
        .map(|v| match v {
            Json::Number(n) => n.as_str().parse::<f32>().map_err(|_| bad()).and_then(|f| {
                if !f.is_finite() || reference::fp::flush(f) < 0.0 {
                    Err(bad())
                } else {
                    Ok(f)
                }
            }),
            _ => Err(bad()),
        })
        .collect()
}

fn read_rows(file: Option<&str>, kind: PreferenceLossKind) -> Result<Vec<Row>> {
    let Some(path) = file else {
        return Ok(BUILTIN_PREFS
            .iter()
            .enumerate()
            .map(|(i, &(p, c, r))| Row {
                text: [p.to_string(), c.to_string(), r.to_string()],
                line: i + 1,
                weights: None,
            })
            .collect());
    };
    let text = std::fs::read_to_string(path).map_err(|e| bad_data(path, 1, e))?;
    let mut rows = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let line = i + 1;
        let j = json::parse(raw).map_err(|e| bad_data(path, line, e))?;
        let field = |key| {
            j.get(key)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| bad_data(path, line, format!("missing string {key:?}")))
        };
        let text = [field("prompt")?, field("chosen")?, field("rejected")?];
        let weights = if kind == PreferenceLossKind::TokenWeighted {
            let ordinal = rows.len() + 1;
            Some([
                weights(&j, "chosen", "chosen_weights", ordinal)?,
                weights(&j, "rejected", "rejected_weights", ordinal)?,
            ])
        } else {
            if j.get("chosen_weights").is_some() || j.get("rejected_weights").is_some() {
                return Err(cli_error(
                    "token weight fields require --loss token-weighted",
                ));
            }
            None
        };
        rows.push(Row {
            text,
            line,
            weights,
        });
    }
    if rows.is_empty() {
        return Err(bad_data(path, 1, "no preference pairs found"));
    }
    Ok(rows)
}

impl PreferenceData {
    pub(super) fn read(
        model: &Path,
        file: Option<&str>,
        kind: PreferenceLossKind,
        raw: bool,
    ) -> Result<Self> {
        Self::read_with_rollout(model, file, kind, raw, None)
    }

    pub(super) fn read_with_rollout(
        model: &Path, file: Option<&str>, kind: PreferenceLossKind, raw: bool,
        rollout_header: Option<&rustymetal::lora::train_probe::rollout_header::RolloutHeader>,
    ) -> Result<Self> {
        let rows = read_rows(file, kind)?;
        let needs_vocab = kind == PreferenceLossKind::TokenWeighted;
        let (tok, vocab) = if model
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let header = rustymetal::gguf::parse_header_from_file(model)?;
            let vocab = needs_vocab
                .then(|| gguf_train_head_vocab(&header))
                .transpose()?;
            (Tokenizer::from_gguf_header(&header)?, vocab)
        } else {
            let vocab = needs_vocab
                .then(|| inspect_hf_train_head_vocab(model))
                .transpose()?;
            (Tokenizer::from_file(model.join("tokenizer.json"))?, vocab)
        };
        let delim = if raw {
            ChatDelimiters::raw()
        } else {
            ChatDelimiters::detect(&tok)?
        };
        let mut pairs = Vec::with_capacity(rows.len());
        let mut weighted = vocab.map(|_| Vec::with_capacity(rows.len()));
        for Row {
            text: [p, c, r],
            line,
            weights,
        } in rows
        {
            let pair = delim.encode_pair(&tok, &p, &c, &r).map_err(|err| {
                if let Some(path) = file {
                    bad_data(path, line, err)
                } else {
                    err
                }
            })?;
            if let (Some(output), Some([w, l]), Some(vocab)) = (&mut weighted, weights, vocab) {
                let weighted_pair =
                    WeightedPreferencePair::new(pair.clone(), w, l, pairs.len() + 1)?;
                weighted_pair.validate_target_vocab(vocab)?;
                output.push(weighted_pair);
            }
            pairs.push(pair);
        }
        let pad_candidate = [
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<｜end▁of▁sentence｜>",
        ]
        .iter()
        .find_map(|t| tok.token_to_id(t));
        Ok(Self {
            pairs,
            weighted,
            delim,
            pad_candidate,
            stop_ids: rollout_header.map(|header| rustymetal::dpo::resolve_vfdpo_stop_ids(
                &tok, header.eos.iter().copied(), (!raw).then_some(delim.turn_close), header.vocab,
            )),
        })
    }

    pub(super) fn pad(&self, vocab: usize) -> u32 {
        self.pad_candidate
            .filter(|&id| (id as usize) < vocab)
            .unwrap_or(0)
    }

    pub(super) fn weights_digest(&self) -> Option<String> {
        self.weighted.as_deref().map(weights_sha256)
    }
}

pub(super) fn widths(pairs: &[PreferencePair]) -> (usize, usize) {
    pairs.iter().fold((1, 1), |(w, l), p| {
        (
            w.max(p.chosen_tokens.len().saturating_sub(1)),
            l.max(p.rejected_tokens.len().saturating_sub(1)),
        )
    })
}
