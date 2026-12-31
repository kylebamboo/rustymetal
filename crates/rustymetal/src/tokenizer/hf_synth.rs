//! Reverse GGUF -> Hugging Face `tokenizer.json`, `tokenizer_config.json`, and conditional
//! `chat_template.jinja` synthesis.
//!
//! Operates strictly on `&Header` inside `M2` (zero `mmap`, zero GPU, `#![deny(unsafe_code)]`).

#[cfg(test)]
mod tests;

use super::gguf::{
    GEMMA4_PRES, GgufSpecialClassification, INKLING2_PRES, LLAMA3_PRES, LLAMA4_PRES, QWEN2_PRES,
    TEKKEN_PRES, TYPE_NORMAL, classify_gguf_specials, ferr,
};
use super::pretokenize::{
    GPT4O_PATTERN, LLAMA3_PATTERN, QWEN35_PATTERN, QWEN_PATTERN, TEKKEN_PATTERN_M,
};
use super::{MAX_VOCAB, Tokenizer};
use crate::gguf::hf_synth::write_atomic_batch_nofollow;
use crate::gguf::{Header, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Synthesized Hugging Face tokenizer directory artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedTokenizerFiles {
    pub tokenizer_json: String,
    pub tokenizer_config_json: String,
    /// Present ONLY when `tokenizer.chat_template` exists and is non-empty in GGUF metadata.
    pub chat_template_jinja: Option<String>,
}

enum SynthKind {
    Gpt2 {
        pattern: &'static str,
        ignore_merges: bool,
        allow_empty_merges: bool,
    },
    Gemma4,
}

fn unsupported_tok(model: &str, pre: Option<&str>) -> Error {
    Error::Unsupported(format!(
        "gguf hf-synth: unsupported GGUF tokenizer model {model:?} (pre={pre:?})"
    ))
}

fn header_str<'a>(h: &'a Header, key: &str) -> Result<Option<&'a str>> {
    match h.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| ferr(format!("{key} must be a string, got {}", v.type_name()))),
    }
}

fn header_u32(h: &Header, key: &str) -> Result<Option<u32>> {
    match h.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| ferr(format!("{key} must be a token id"))),
    }
}

fn header_bool(h: &Header, key: &str, default: bool) -> Result<bool> {
    match h.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| ferr(format!("{key} must be a bool"))),
    }
}

fn resolve_synth_kind(model: &str, pre: Option<&str>) -> Result<SynthKind> {
    match model {
        "gpt2" => {
            let Some(p) = pre else {
                return Err(unsupported_tok(model, pre));
            };
            if QWEN2_PRES.contains(&p) {
                Ok(SynthKind::Gpt2 {
                    pattern: QWEN_PATTERN,
                    ignore_merges: false,
                    allow_empty_merges: false,
                })
            } else if p == "qwen35" {
                Ok(SynthKind::Gpt2 {
                    pattern: QWEN35_PATTERN,
                    ignore_merges: false,
                    allow_empty_merges: false,
                })
            } else if p == "qwen4" {
                Ok(SynthKind::Gpt2 {
                    pattern: QWEN35_PATTERN,
                    ignore_merges: true,
                    allow_empty_merges: false,
                })
            } else if LLAMA3_PRES.contains(&p) || p == "lfm2" {
                Ok(SynthKind::Gpt2 {
                    pattern: LLAMA3_PATTERN,
                    ignore_merges: true,
                    allow_empty_merges: false,
                })
            } else if p == "glm4" {
                Ok(SynthKind::Gpt2 {
                    pattern: LLAMA3_PATTERN,
                    ignore_merges: false,
                    allow_empty_merges: false,
                })
            } else if LLAMA4_PRES.contains(&p) {
                Ok(SynthKind::Gpt2 {
                    pattern: GPT4O_PATTERN,
                    ignore_merges: false,
                    allow_empty_merges: false,
                })
            } else if INKLING2_PRES.contains(&p) {
                Ok(SynthKind::Gpt2 {
                    pattern: GPT4O_PATTERN,
                    ignore_merges: true,
                    allow_empty_merges: false,
                })
            } else if TEKKEN_PRES.contains(&p) {
                Ok(SynthKind::Gpt2 {
                    pattern: TEKKEN_PATTERN_M,
                    ignore_merges: true,
                    allow_empty_merges: true,
                })
            } else {
                Err(unsupported_tok(model, pre))
            }
        }
        "gemma4" => match pre {
            None => Ok(SynthKind::Gemma4),
            Some(p) if GEMMA4_PRES.contains(&p) => Ok(SynthKind::Gemma4),
            _ => Err(unsupported_tok(model, pre)),
        },
        _ => Err(unsupported_tok(model, pre)),
    }
}

fn build_post_processor(
    kind: &SynthKind,
    tokens: &[String],
    bos: Option<u32>,
    eos: Option<u32>,
) -> Json {
    if bos.is_none() && eos.is_none() {
        return match kind {
            SynthKind::Gpt2 { .. } => Json::Object(vec![
                ("add_prefix_space".into(), Json::Bool(false)),
                ("trim_offsets".into(), Json::Bool(false)),
                ("type".into(), Json::String("ByteLevel".into())),
                ("use_regex".into(), Json::Bool(false)),
            ]),
            SynthKind::Gemma4 => Json::Null,
        };
    }

    let mut single = Vec::new();
    let mut specials: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(b) = bos {
        let s = tokens[b as usize].clone();
        single.push(Json::Object(vec![(
            "SpecialToken".into(),
            Json::Object(vec![
                ("id".into(), Json::String(s.clone())),
                ("type_id".into(), Json::from_u64(0)),
            ]),
        )]));
        specials.insert(s, b);
    }
    single.push(Json::Object(vec![(
        "Sequence".into(),
        Json::Object(vec![
            ("id".into(), Json::String("A".into())),
            ("type_id".into(), Json::from_u64(0)),
        ]),
    )]));
    if let Some(e) = eos {
        let s = tokens[e as usize].clone();
        single.push(Json::Object(vec![(
            "SpecialToken".into(),
            Json::Object(vec![
                ("id".into(), Json::String(s.clone())),
                ("type_id".into(), Json::from_u64(0)),
            ]),
        )]));
        specials.entry(s).or_insert(e);
    }

    let special_entries: Vec<(String, Json)> = specials
        .into_iter()
        .map(|(text, id)| {
            let entry = Json::Object(vec![
                ("id".into(), Json::String(text.clone())),
                ("ids".into(), Json::Array(vec![Json::from_u64(u64::from(id))])),
                ("tokens".into(), Json::Array(vec![Json::String(text.clone())])),
            ]);
            (text, entry)
        })
        .collect();

    Json::Object(vec![
        ("pair".into(), Json::Array(Vec::new())),
        ("single".into(), Json::Array(single)),
        ("special_tokens".into(), Json::Object(special_entries)),
        ("type".into(), Json::String("TemplateProcessing".into())),
    ])
}

/// Synthesize canonical `tokenizer.json`, `tokenizer_config.json`, and optional
/// `chat_template.jinja` directly from a GGUF [`Header`] (zero `mmap`, zero GPU).
pub fn synthesize_hf_tokenizer_from_header(header: &Header) -> Result<SynthesizedTokenizerFiles> {
    let model = header_str(header, "tokenizer.ggml.model")?
        .ok_or_else(|| ferr("missing tokenizer.ggml.model"))?;
    let raw_pre = header_str(header, "tokenizer.ggml.pre")?;
    let effective_pre = raw_pre.or(if model == "gemma4" { Some("gemma4") } else { None });
    let kind = resolve_synth_kind(model, effective_pre)?;

    // Reject lstrip/rstrip models matching `tokenizer/gguf.rs:236`.
    let name = header_str(header, "general.name")?.unwrap_or("").to_lowercase();
    let arch = header_str(header, "general.architecture")?.unwrap_or("");
    if ["phi-3", "phi3", "modern-bert"].iter().any(|m| name.contains(m))
        || ["nomic-bert-moe", "jina-bert-v3"].contains(&arch)
    {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: model {name:?} / {arch:?} requires unmodelled special-token space stripping"
        )));
    }

    let tokens = header
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .and_then(|a| a.as_strings())
        .ok_or_else(|| ferr("tokenizer.ggml.tokens must be an array of strings"))?;
    let n = tokens.len();
    if n == 0 || n > MAX_VOCAB {
        return Err(ferr(format!("{n} tokens (1 to {MAX_VOCAB} supported)")));
    }

    let types: Vec<i32> = match header.get("tokenizer.ggml.token_type") {
        None => vec![TYPE_NORMAL; n],
        Some(v) => {
            let t = v
                .as_array()
                .and_then(|a| a.as_i32s())
                .ok_or_else(|| ferr("tokenizer.ggml.token_type must be an array of i32"))?;
            if t.len() != n {
                return Err(ferr(format!("{} token types for {n} tokens", t.len())));
            }
            t.to_vec()
        }
    };

    // Reject duplicate token strings mapped to conflicting IDs.
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(n);
    for (i, tok) in tokens.iter().enumerate() {
        let id = i as u32;
        if let Some(prev) = vocab.insert(tok.clone(), id) {
            return Err(Error::Format(format!(
                "gguf hf-synth: duplicate token string {tok:?} at ids {prev} and {id}"
            )));
        }
    }

    let GgufSpecialClassification { special, control, unknown, mut added } =
        classify_gguf_specials(header, tokens, &types, &vocab)?;
    added.sort_by_key(|t| t.id);

    // Parse and validate merges.
    let allow_empty_merges = matches!(kind, SynthKind::Gpt2 { allow_empty_merges: true, .. });
    let merge_list: &[String] = match header.get("tokenizer.ggml.merges") {
        None if allow_empty_merges => &[],
        Some(v) => v
            .as_array()
            .and_then(|a| a.as_strings())
            .ok_or_else(|| ferr("tokenizer.ggml.merges must be an array of strings"))?,
        None => return Err(ferr("tokenizer.ggml.merges must be an array of strings")),
    };

    let mut seen_merges: HashSet<(String, String)> = HashSet::with_capacity(merge_list.len());
    let mut merge_referenced_ids: HashSet<u32> = HashSet::new();
    let mut merges_json: Vec<Json> = Vec::with_capacity(merge_list.len());
    for m in merge_list {
        let pos = m
            .as_bytes()
            .iter()
            .skip(1)
            .position(|&b| b == b' ')
            .map(|p| p + 1)
            .ok_or_else(|| ferr(format!("merge {m:?} has no space")))?;
        let (a, b) = (&m[..pos], &m[pos + 1..]);
        if a.is_empty() || b.is_empty() {
            return Err(ferr(format!("merge {m:?} has empty part")));
        }
        if !seen_merges.insert((a.to_string(), b.to_string())) {
            return Err(ferr(format!("duplicate merge {m:?}")));
        }
        let ab = format!("{a}{b}");
        match kind {
            SynthKind::Gpt2 { .. } => {
                let ia = vocab
                    .get(a)
                    .copied()
                    .ok_or_else(|| ferr(format!("merge token {a:?} not in the vocabulary")))?;
                let ib = vocab
                    .get(b)
                    .copied()
                    .ok_or_else(|| ferr(format!("merge token {b:?} not in the vocabulary")))?;
                let im = vocab
                    .get(&ab)
                    .copied()
                    .ok_or_else(|| ferr(format!("merge token {ab:?} not in the vocabulary")))?;
                merge_referenced_ids.insert(ia);
                merge_referenced_ids.insert(ib);
                merge_referenced_ids.insert(im);
            }
            SynthKind::Gemma4 => {
                for s in [a, b, ab.as_str()] {
                    if let Some(&id) = vocab.get(s) {
                        merge_referenced_ids.insert(id);
                    }
                }
            }
        }
        if a.contains(' ') || b.contains(' ') {
            merges_json.push(Json::Array(vec![
                Json::String(a.to_string()),
                Json::String(b.to_string()),
            ]));
        } else {
            merges_json.push(Json::String(m.clone()));
        }
    }

    // Resolve BOS/EOS post-processor settings via `Tokenizer::gguf_bos`.
    let in_vocab = |id: Option<u32>| id.filter(|&i| (i as usize) < n);
    let bos = Tokenizer::gguf_bos(header)?;
    let add_eos = header_bool(header, "tokenizer.ggml.add_eos_token", false)?;
    let eos_meta_id = in_vocab(header_u32(header, "tokenizer.ggml.eos_token_id")?);
    let eos_pp = if add_eos {
        let id = eos_meta_id.unwrap_or(11);
        if (id as usize) >= n {
            return Err(ferr("EOS token id outside the vocabulary"));
        }
        Some(id)
    } else {
        None
    };

    let bos_meta_id = in_vocab(header_u32(header, "tokenizer.ggml.bos_token_id")?).or(bos);
    let eos_cfg_id = eos_meta_id.or(eos_pp);
    let unk_id = in_vocab(header_u32(header, "tokenizer.ggml.unknown_token_id")?);
    let pad_id = in_vocab(header_u32(header, "tokenizer.ggml.padding_token_id")?);

    // Build `model.vocab` (all non-added tokens plus any merge-referenced tokens).
    let mut vocab_entries: Vec<(String, Json)> = Vec::with_capacity(n);
    for (i, tok) in tokens.iter().enumerate() {
        let id = i as u32;
        if !special[i] || merge_referenced_ids.contains(&id) {
            vocab_entries.push((tok.clone(), Json::from_u64(u64::from(id))));
        }
    }

    let added_tokens_json: Vec<Json> = added
        .iter()
        .map(|a| {
            let idx = a.id as usize;
            let is_special = control[idx] || unknown[idx];
            Json::Object(vec![
                ("content".into(), Json::String(a.content.clone())),
                ("id".into(), Json::from_u64(u64::from(a.id))),
                ("lstrip".into(), Json::Bool(false)),
                ("normalized".into(), Json::Bool(false)),
                ("rstrip".into(), Json::Bool(false)),
                ("single_word".into(), Json::Bool(false)),
                ("special".into(), Json::Bool(is_special)),
            ])
        })
        .collect();

    let unk_json = unk_id
        .map(|id| Json::String(tokens[id as usize].clone()))
        .unwrap_or(Json::Null);

    let (normalizer, pre_tokenizer, decoder, byte_fallback, ignore_merges) = match kind {
        SynthKind::Gpt2 { pattern, ignore_merges, .. } => {
            let pt = Json::Object(vec![
                (
                    "pretokenizers".into(),
                    Json::Array(vec![
                        Json::Object(vec![
                            ("behavior".into(), Json::String("Isolated".into())),
                            ("invert".into(), Json::Bool(false)),
                            (
                                "pattern".into(),
                                Json::Object(vec![("Regex".into(), Json::String(pattern.into()))]),
                            ),
                            ("type".into(), Json::String("Split".into())),
                        ]),
                        Json::Object(vec![
                            ("add_prefix_space".into(), Json::Bool(false)),
                            ("trim_offsets".into(), Json::Bool(true)),
                            ("type".into(), Json::String("ByteLevel".into())),
                            ("use_regex".into(), Json::Bool(false)),
                        ]),
                    ]),
                ),
                ("type".into(), Json::String("Sequence".into())),
            ]);
            let dec = Json::Object(vec![
                ("add_prefix_space".into(), Json::Bool(true)),
                ("trim_offsets".into(), Json::Bool(true)),
                ("type".into(), Json::String("ByteLevel".into())),
                ("use_regex".into(), Json::Bool(true)),
            ]);
            (Json::Null, pt, dec, false, ignore_merges)
        }
        SynthKind::Gemma4 => {
            // Exact key counts validated by `tokenizer/load.rs:34-69`.
            let norm = Json::Object(vec![
                ("content".into(), Json::String("\u{2581}".into())),
                ("pattern".into(), Json::Object(vec![("String".into(), Json::String(" ".into()))])),
                ("type".into(), Json::String("Replace".into())),
            ]);
            let pt = Json::Object(vec![
                ("behavior".into(), Json::String("MergedWithPrevious".into())),
                ("invert".into(), Json::Bool(false)),
                ("pattern".into(), Json::Object(vec![("String".into(), Json::String(" ".into()))])),
                ("type".into(), Json::String("Split".into())),
            ]);
            let dec = Json::Object(vec![
                (
                    "decoders".into(),
                    Json::Array(vec![
                        Json::Object(vec![
                            ("content".into(), Json::String(" ".into())),
                            (
                                "pattern".into(),
                                Json::Object(vec![("String".into(), Json::String("\u{2581}".into()))]),
                            ),
                            ("type".into(), Json::String("Replace".into())),
                        ]),
                        Json::Object(vec![("type".into(), Json::String("ByteFallback".into()))]),
                        Json::Object(vec![("type".into(), Json::String("Fuse".into()))]),
                    ]),
                ),
                ("type".into(), Json::String("Sequence".into())),
            ]);
            (norm, pt, dec, true, false)
        }
    };

    let post_processor = build_post_processor(&kind, tokens, bos, eos_pp);

    let model_json = Json::Object(vec![
        ("byte_fallback".into(), Json::Bool(byte_fallback)),
        ("continuing_subword_prefix".into(), Json::String(String::new())),
        ("dropout".into(), Json::Null),
        ("end_of_word_suffix".into(), Json::String(String::new())),
        ("fuse_unk".into(), Json::Bool(false)),
        ("ignore_merges".into(), Json::Bool(ignore_merges)),
        ("merges".into(), Json::Array(merges_json)),
        ("type".into(), Json::String("BPE".into())),
        ("unk_token".into(), unk_json),
        ("vocab".into(), Json::Object(vocab_entries)),
    ]);

    let tokenizer_doc = Json::Object(vec![
        ("added_tokens".into(), Json::Array(added_tokens_json)),
        ("decoder".into(), decoder),
        ("model".into(), model_json),
        ("normalizer".into(), normalizer),
        ("post_processor".into(), post_processor),
        ("pre_tokenizer".into(), pre_tokenizer),
        ("version".into(), Json::String("1.0".into())),
    ]);

    // Build `tokenizer_config.json` and optional `chat_template.jinja`.
    let chat_template = header_str(header, "tokenizer.chat_template")?
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let model_max_length = if !arch.is_empty() {
        header.get_usize(&format!("{arch}.context_length"))?.map(|x| x as u64)
    } else {
        None
    };

    let added_decoder_entries: Vec<(String, Json)> = added
        .iter()
        .map(|a| {
            let idx = a.id as usize;
            let is_special = control[idx] || unknown[idx];
            (
                a.id.to_string(),
                Json::Object(vec![
                    ("content".into(), Json::String(a.content.clone())),
                    ("lstrip".into(), Json::Bool(false)),
                    ("normalized".into(), Json::Bool(false)),
                    ("rstrip".into(), Json::Bool(false)),
                    ("single_word".into(), Json::Bool(false)),
                    ("special".into(), Json::Bool(is_special)),
                ]),
            )
        })
        .collect();

    let mut tc_entries: Vec<(String, Json)> = vec![
        ("add_bos_token".into(), Json::Bool(bos.is_some())),
        ("add_eos_token".into(), Json::Bool(eos_pp.is_some())),
        ("add_prefix_space".into(), Json::Bool(false)),
        ("added_tokens_decoder".into(), Json::Object(added_decoder_entries)),
        ("tokenizer_class".into(), Json::String("PreTrainedTokenizerFast".into())),
    ];
    if let Some(id) = bos_meta_id {
        tc_entries.push(("bos_token".into(), Json::String(tokens[id as usize].clone())));
    }
    if let Some(id) = eos_cfg_id {
        tc_entries.push(("eos_token".into(), Json::String(tokens[id as usize].clone())));
    }
    if let Some(id) = unk_id {
        tc_entries.push(("unk_token".into(), Json::String(tokens[id as usize].clone())));
    }
    if let Some(id) = pad_id {
        tc_entries.push(("pad_token".into(), Json::String(tokens[id as usize].clone())));
    }
    if let Some(max_len) = model_max_length {
        tc_entries.push(("model_max_length".into(), Json::from_u64(max_len)));
    }
    if let Some(ref ct) = chat_template {
        tc_entries.push(("chat_template".into(), Json::String(ct.clone())));
    }

    Ok(SynthesizedTokenizerFiles {
        tokenizer_json: tokenizer_doc.to_canonical_sorted_string(),
        tokenizer_config_json: Json::Object(tc_entries).to_canonical_sorted_string(),
        chat_template_jinja: chat_template,
    })
}

/// Synthesize and atomically publish `tokenizer.json`, `tokenizer_config.json`, and conditional
/// `chat_template.jinja` into `dir`, refusing incompatible existing `chat_template.{jinja,json}`
/// sidecars before writing.
pub fn write_hf_tokenizer_files(
    dir: &Path,
    header: &Header,
    overwrite: bool,
) -> Result<SynthesizedTokenizerFiles> {
    let files_out = synthesize_hf_tokenizer_from_header(header)?;
    let mut batch: Vec<(&str, &[u8])> = vec![
        ("tokenizer.json", files_out.tokenizer_json.as_bytes()),
        ("tokenizer_config.json", files_out.tokenizer_config_json.as_bytes()),
    ];
    let forbidden: &[&str] = if let Some(ref jinja) = files_out.chat_template_jinja {
        batch.push(("chat_template.jinja", jinja.as_bytes()));
        &["chat_template.json"]
    } else {
        &["chat_template.jinja", "chat_template.json"]
    };
    write_atomic_batch_nofollow(dir, &batch, forbidden, overwrite)?;
    Ok(files_out)
}

#[cfg(test)]
#[test]
fn refuses_spm() {
    tests::run_refuses_spm();
}
