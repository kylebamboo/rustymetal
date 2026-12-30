//! Tokenizer decoder parsing and bounded single-token decoding.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::Result;
use crate::json::{Json, MAX_DEPTH};

use super::super::{fmt_err, spm_bpe::parse_hex_byte_token, unsupported};
use super::VocabEntry;

const EMPTY_REPLACE: &str = "Replace decoder pattern must be non-empty";
const PIECE_BUDGET: &str = "Engram decoder piece byte limit exceeded";
const WORK_BUDGET: &str = "Engram decoder cumulative byte limit exceeded";

#[derive(Clone, Copy)]
pub(super) enum DecoderStep<'a> {
    ByteLevel,
    ByteFallback,
    Fuse,
    Metaspace {
        replacement: char,
        strip_prefix: bool,
    },
    Replace {
        pattern: &'a str,
        content: &'a str,
    },
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
}

pub(super) fn parse_decoder(decoder: Option<&Json>, limit: usize) -> Result<Vec<DecoderStep<'_>>> {
    let mut steps = Vec::new();
    if let Some(decoder) = decoder.filter(|d| !d.is_null()) {
        let mut remaining = limit;
        parse_node(decoder, 0, &mut remaining, &mut steps)?;
    }
    Ok(steps)
}

fn parse_node<'a>(
    decoder: &'a Json,
    depth: usize,
    remaining_nodes: &mut usize,
    steps: &mut Vec<DecoderStep<'a>>,
) -> Result<()> {
    if depth >= MAX_DEPTH {
        return Err(fmt_err("Engram decoder nesting limit exceeded"));
    }
    *remaining_nodes = remaining_nodes
        .checked_sub(1)
        .ok_or_else(|| fmt_err("Engram decoder step limit exceeded"))?;
    let kind = decoder
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| fmt_err("decoder type must be a string"))?;
    let step = match kind {
        "ByteLevel" => DecoderStep::ByteLevel,
        "ByteFallback" => DecoderStep::ByteFallback,
        "Fuse" => DecoderStep::Fuse,
        "Metaspace" => {
            let replacement = match decoder.get("replacement") {
                Some(value) => single_char(value, "Metaspace replacement")?,
                None => '▁',
            };
            let strip_prefix = match decoder.get("prepend_scheme") {
                Some(value) => match value.as_str() {
                    Some(scheme)
                        if scheme.eq_ignore_ascii_case("always")
                            || scheme.eq_ignore_ascii_case("first") =>
                    {
                        true
                    }
                    Some(scheme) if scheme.eq_ignore_ascii_case("never") => false,
                    _ => return Err(fmt_err("invalid Metaspace prepend_scheme")),
                },
                None => decoder.get("add_prefix_space").map_or(Ok(true), |value| {
                    value
                        .as_bool()
                        .ok_or_else(|| fmt_err("Metaspace add_prefix_space must be a boolean"))
                })?,
            };
            DecoderStep::Metaspace {
                replacement,
                strip_prefix,
            }
        }
        "Replace" => {
            let Some([(key, Json::String(pattern))]) =
                decoder.get("pattern").and_then(Json::as_object)
            else {
                return Err(unsupported(
                    "Replace decoder requires a literal String pattern",
                ));
            };
            if key != "String" {
                return Err(unsupported(
                    "Replace decoder requires a literal String pattern",
                ));
            }
            if pattern.is_empty() {
                return Err(fmt_err(EMPTY_REPLACE));
            }
            let content = decoder
                .get("content")
                .and_then(Json::as_str)
                .ok_or_else(|| fmt_err("Replace decoder content must be a string"))?;
            DecoderStep::Replace { pattern, content }
        }
        "Strip" => {
            let content = decoder
                .get("content")
                .ok_or_else(|| fmt_err("missing Strip content"))?;
            DecoderStep::Strip {
                content: single_char(content, "Strip content")?,
                start: strip_count(decoder, "start")?,
                stop: strip_count(decoder, "stop")?,
            }
        }
        "Sequence" => {
            let children = decoder
                .get("decoders")
                .and_then(Json::as_array)
                .ok_or_else(|| fmt_err("Sequence decoders must be an array"))?;
            for child in children {
                parse_node(child, depth + 1, remaining_nodes, steps)?;
            }
            return Ok(());
        }
        _ => {
            return Err(unsupported(format!(
                "unsupported Engram decoder type {kind:?}"
            )));
        }
    };
    steps.push(step);
    Ok(())
}

fn single_char(value: &Json, field: &str) -> Result<char> {
    let mut chars = value.as_str().unwrap_or_default().chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(fmt_err(format!("{field} must be one character"))),
    }
}

fn strip_count(decoder: &Json, field: &str) -> Result<usize> {
    decoder.get(field).map_or(Ok(0), |value| {
        value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| fmt_err(format!("Strip {field} must be a non-negative integer")))
    })
}

struct DecodeBudget<'a> {
    piece_cap: usize,
    remaining: &'a mut usize,
}

impl DecodeBudget<'_> {
    fn charge(&mut self, already_emitted: usize, len: usize) -> Result<()> {
        if !already_emitted
            .checked_add(len)
            .is_some_and(|n| n <= self.piece_cap)
        {
            return Err(fmt_err(PIECE_BUDGET));
        }
        *self.remaining = self
            .remaining
            .checked_sub(len)
            .ok_or_else(|| fmt_err(WORK_BUDGET))?;
        Ok(())
    }

    fn append(&mut self, out: &mut String, text: &str) -> Result<()> {
        self.charge(out.len(), text.len())?;
        out.push_str(text);
        Ok(())
    }
}

pub(super) fn decode_single_token<'a>(
    entry: VocabEntry<'a>,
    steps: &[DecoderStep<'_>],
    char_bytes: &HashMap<char, u8>,
    piece_cap: usize,
    remaining: &mut usize,
) -> Result<Cow<'a, str>> {
    let mut budget = DecodeBudget {
        piece_cap,
        remaining,
    };
    budget.charge(0, entry.piece.len())?;
    let mut current = Cow::Borrowed(entry.piece);
    for step in steps {
        let next = match *step {
            DecoderStep::ByteLevel => Some(decode_byte_level(&current, char_bytes, &mut budget)?),
            DecoderStep::ByteFallback if !entry.is_added => {
                decode_byte_fallback(&current, &mut budget)?
            }
            DecoderStep::Metaspace {
                replacement,
                strip_prefix,
            } if !entry.is_added => {
                let text = if strip_prefix {
                    current.strip_prefix(replacement).unwrap_or(&current)
                } else {
                    &current
                };
                let mapped = || text.chars().map(|c| if c == replacement { ' ' } else { c });
                let len = mapped().map(char::len_utf8).sum();
                budget.charge(0, len)?;
                let mut out = String::with_capacity(len);
                out.extend(mapped());
                Some(out)
            }
            DecoderStep::Strip {
                content,
                start,
                stop,
            } if !entry.is_added => {
                let mut text = current.as_ref();
                for _ in 0..start {
                    let Some(rest) = text.strip_prefix(content) else {
                        break;
                    };
                    text = rest;
                }
                for _ in 0..stop {
                    let Some(rest) = text.strip_suffix(content) else {
                        break;
                    };
                    text = rest;
                }
                budget.charge(0, text.len())?;
                Some(text.to_owned())
            }
            DecoderStep::Replace { pattern, content } if !entry.is_added => {
                replace_literal(&current, pattern, content, &mut budget)?
            }
            _ => None,
        };
        if let Some(next) = next {
            current = Cow::Owned(next);
        } else {
            budget.charge(0, current.len())?;
        }
    }
    Ok(current)
}

fn replace_literal(
    text: &str,
    pattern: &str,
    content: &str,
    budget: &mut DecodeBudget<'_>,
) -> Result<Option<String>> {
    if pattern.is_empty() {
        return Err(fmt_err(EMPTY_REPLACE));
    }
    // Search setup scans the pattern even when it cannot fit in the token.
    if pattern.len() > text.len() {
        return Ok(None);
    }
    let count = text.matches(pattern).count();
    if count == 0 {
        return Ok(None);
    }
    let retained = text.len() - count * pattern.len(); // Non-overlapping matches.
    let len = count
        .checked_mul(content.len())
        .and_then(|added| retained.checked_add(added))
        .ok_or_else(|| fmt_err(PIECE_BUDGET))?;
    budget.charge(0, len)?;

    let mut out = String::with_capacity(len);
    let mut start = 0;
    for (at, matched) in text.match_indices(pattern) {
        out.push_str(&text[start..at]);
        out.push_str(content);
        start = at + matched.len();
    }
    out.push_str(&text[start..]);
    Ok(Some(out))
}

fn decode_byte_fallback(text: &str, budget: &mut DecodeBudget<'_>) -> Result<Option<String>> {
    let bytes = text.as_bytes();
    if bytes.len() == 6
        && bytes[3].is_ascii_hexdigit()
        && bytes[4].is_ascii_hexdigit()
        && let Some(byte) = parse_hex_byte_token(text)
    {
        let c = if byte.is_ascii() {
            char::from(byte)
        } else {
            '\u{FFFD}'
        };
        budget.charge(0, c.len_utf8())?;
        return Ok(Some(c.to_string()));
    }
    Ok(None)
}

fn decode_byte_level(
    text: &str,
    char_bytes: &HashMap<char, u8>,
    budget: &mut DecodeBudget<'_>,
) -> Result<String> {
    let mut out = String::new();
    let mut run = Vec::new();
    for c in text.chars() {
        if let Some(&byte) = char_bytes.get(&c) {
            run.push(byte);
        } else {
            append_utf8_run(&mut out, &run, budget)?;
            run.clear();
            budget.append(&mut out, c.encode_utf8(&mut [0; 4]))?;
        }
    }
    append_utf8_run(&mut out, &run, budget)?;
    Ok(out)
}

fn append_utf8_run(out: &mut String, run: &[u8], budget: &mut DecodeBudget<'_>) -> Result<()> {
    for chunk in run.utf8_chunks() {
        budget.append(out, chunk.valid())?;
        if !chunk.invalid().is_empty() {
            budget.append(out, "\u{FFFD}")?;
        }
    }
    Ok(())
}
