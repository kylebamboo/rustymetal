//! WordPiece (`"bert"` / `"wpm"`) and Unigram (`"t5"`) GGUF tokenizer metadata.
//! The BPE path, including the pre-tokenizer fingerprint, stays in `tokenizer.rs`.
//! Keys match `tokenizer/wordpiece_load.rs` and `tokenizer/unigram_gguf.rs`.

use super::{ferr, read_json_opt, unsup};
use crate::gguf::keys::SEP_ID_LEGACY;
use crate::gguf::{ArrayValue, Value};
use crate::json::Json;
use crate::Result;
use std::path::Path;

const TY_NORMAL: i32 = 1;
const TY_UNKNOWN: i32 = 2;
const TY_CONTROL: i32 = 3;
const TY_USER: i32 = 4;
const TY_UNUSED: i32 = 5;

struct AddedPiece {
    id: u32,
    content: String,
    special: bool,
}

fn added_pieces(tj: &Json) -> Result<Vec<AddedPiece>> {
    let mut out = vec![];
    for a in tj.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
        let id = a.get("id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr("added token without an id"))?;
        let content = a.get("content").and_then(Json::as_str).ok_or_else(|| ferr("added token without content"))?.to_string();
        out.push(AddedPiece { id, content, special: a.get("special").and_then(Json::as_bool).unwrap_or(false) });
    }
    Ok(out)
}

fn tc_token(tc: Option<&Json>, key: &str) -> Option<String> {
    let e = tc?.get(key)?;
    if e.is_null() {
        return None;
    }
    e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string))
}

fn cfg_token_id(cfg: &Json, key: &str) -> Option<u32> {
    cfg.get(key).filter(|v| !v.is_null()).and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok())
}

fn opt_bool_field(n: &Json, key: &str, default: bool) -> Result<bool> {
    match n.get(key).filter(|v| !v.is_null()) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| ferr(format!("normalizer {key} is not a boolean"))),
    }
}

/// `(lowercase, strip_accents)` for normalizers the GGUF `"bert"`/`"wpm"` loader can match.
/// That loader hardcodes `clean_text`, `handle_chinese_chars`, and `nfc = false`. A null
/// normalizer, `NFC`, and a BertNormalizer that turns cleaning or CJK spacing off are refused.
/// `NFD`, `Lowercase`, `StripAccents`, and a sequence of those stay.
fn wordpiece_norm_flags(n: &Json) -> Result<(bool, bool)> {
    if n.is_null() {
        return Err(unsup("WordPiece normalizer is null or missing (the GGUF bert/wpm loader always cleans text and spaces CJK)"));
    }
    fn walk(n: &Json, lower: &mut bool, strip: &mut bool) -> Result<()> {
        match n.get("type").and_then(Json::as_str) {
            Some("BertNormalizer") => {
                if !opt_bool_field(n, "clean_text", true)? {
                    return Err(unsup("WordPiece BertNormalizer clean_text=false"));
                }
                if !opt_bool_field(n, "handle_chinese_chars", true)? {
                    return Err(unsup("WordPiece BertNormalizer handle_chinese_chars=false"));
                }
                *lower = opt_bool_field(n, "lowercase", true)?;
                *strip = opt_bool_field(n, "strip_accents", *lower)?;
            }
            Some("Lowercase") => *lower = true,
            Some("StripAccents") => *strip = true,
            Some("NFD") => {}
            Some("NFC") => return Err(unsup("WordPiece normalizer NFC")),
            Some("Sequence") => {
                for x in n.get("normalizers").and_then(Json::as_array).ok_or_else(|| ferr("Sequence normalizer has no normalizers"))? {
                    if !x.is_null() {
                        walk(x, lower, strip)?;
                    }
                }
            }
            other => return Err(unsup(format!("WordPiece normalizer {other:?}"))),
        }
        Ok(())
    }
    let (mut lower, mut strip) = (false, false);
    walk(n, &mut lower, &mut strip)?;
    Ok((lower, strip))
}

/// `true` when the pre-tokenizer splits punctuation, which is what the GGUF loader hardcodes.
/// Null, `BertPreTokenizer`, `Whitespace`, and a sequence of only those are accepted.
fn wordpiece_pretokenizer(pt: &Json) -> Result<()> {
    fn splits(pt: &Json) -> Result<bool> {
        if pt.is_null() {
            return Ok(true);
        }
        match pt.get("type").and_then(Json::as_str) {
            Some("BertPreTokenizer" | "Whitespace") => Ok(true),
            Some("WhitespaceSplit") => Err(unsup("WordPiece pre_tokenizer WhitespaceSplit")),
            Some("Sequence") => {
                let items = pt.get("pretokenizers").and_then(Json::as_array).ok_or_else(|| ferr("Sequence pretokenizer has no pretokenizers"))?;
                let mut split = false;
                for item in items {
                    split |= splits(item)?;
                }
                if !split {
                    return Err(unsup("WordPiece pre_tokenizer Sequence does not split punctuation"));
                }
                Ok(true)
            }
            other => Err(unsup(format!("WordPiece pre_tokenizer {other:?}"))),
        }
    }
    let _ = splits(pt)?;
    Ok(())
}

fn wordpiece_clean_spaces(tj: &Json) -> Result<bool> {
    match tj.get("decoder").filter(|d| !d.is_null()) {
        Some(d) if d.get("type").and_then(Json::as_str) == Some("WordPiece") => match d.get("cleanup").filter(|v| !v.is_null()) {
            None => Ok(true),
            Some(v) => v.as_bool().ok_or_else(|| ferr("WordPiece decoder cleanup is not a boolean")),
        },
        _ => Ok(true),
    }
}

/// Single-sequence prefix and suffix ids. BertProcessing / RobertaProcessing are the BERT cls/sep
/// pair. One id on each side: the GGUF loader has one BOS and one separator.
fn wordpiece_affixes(pp: &Json) -> Result<(Vec<u32>, Vec<u32>)> {
    if pp.is_null() {
        return Ok((vec![], vec![]));
    }
    match pp.get("type").and_then(Json::as_str) {
        Some("ByteLevel") | None => Ok((vec![], vec![])),
        Some("BertProcessing" | "RobertaProcessing") => {
            let id_of = |key: &str| -> Result<u32> {
                let arr = pp.get(key).and_then(Json::as_array).ok_or_else(|| ferr(format!("WordPiece post_processor {key} missing")))?;
                arr.get(1).and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr(format!("WordPiece post_processor {key} id")))
            };
            Ok((vec![id_of("cls")?], vec![id_of("sep")?]))
        }
        Some("TemplateProcessing") => {
            let specials = pp.get("special_tokens");
            let ids_of = |name: &str| -> Result<Vec<u32>> {
                let ids = specials.and_then(|s| s.get(name)).and_then(|s| s.get("ids")).and_then(Json::as_array).ok_or_else(|| ferr(format!("template token {name:?}")))?;
                ids.iter().map(|i| i.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ferr("template id"))).collect()
            };
            let (mut pre, mut suf, mut seen_a) = (vec![], vec![], false);
            for item in pp.get("single").and_then(Json::as_array).ok_or_else(|| ferr("template without single"))? {
                if let Some(s) = item.get("SpecialToken") {
                    let ids = ids_of(s.get("id").and_then(Json::as_str).unwrap_or(""))?;
                    if seen_a { suf.extend(ids) } else { pre.extend(ids) }
                } else if item.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str) == Some("A") && !seen_a {
                    seen_a = true;
                } else {
                    return Err(unsup(format!("WordPiece template item {}", item.to_json())));
                }
            }
            Ok((pre, suf))
        }
        Some("Sequence") => {
            let items = pp.get("processors").and_then(Json::as_array).unwrap_or(&[]);
            if items.len() != 1 {
                return Err(unsup("WordPiece post_processor Sequence with more than one processor"));
            }
            wordpiece_affixes(&items[0])
        }
        other => Err(unsup(format!("WordPiece post_processor {other:?}"))),
    }
}

fn fill_id(slot: &mut Option<u32>, id: Option<u32>) {
    if slot.is_none() {
        *slot = id;
    }
}

/// WordPiece GGUF metadata (`tokenizer.ggml.model` `"bert"` or `"wpm"`).
///
/// Normal tokens are rewritten the way llama.cpp's Bert converter does, which is what
/// `WordPieceMode::GgufPhantom` undoes: a continuation (`continuing_subword_prefix`, default
/// `"##"`) loses that prefix, and any other normal piece gains a leading `▁` (`U+2581`) unless
/// it already has one. Control, unknown, user-defined and unused pieces stay verbatim so special
/// text still matches. A vocabulary that already uses `▁` and has no continuation prefix is
/// `"wpm"` and is not rewritten. `"bert"` is the `##` WordPiece conversion.
pub(super) fn wordpiece_metadata(dir: &Path, tj: &Json, vocab_size: usize, cfg: &Json) -> Result<Vec<(String, Value)>> {
    wordpiece_pretokenizer(tj.get("pre_tokenizer").unwrap_or(&Json::Null))?;
    let model = tj.get("model").ok_or_else(|| ferr("tokenizer.json has no model"))?;
    let prefix = match model.get("continuing_subword_prefix").filter(|v| !v.is_null()) {
        None => "##".to_string(),
        Some(v) => v.as_str().ok_or_else(|| ferr("continuing_subword_prefix is not a string"))?.to_string(),
    };
    let unk_tok = match model.get("unk_token").filter(|v| !v.is_null()) {
        None => "[UNK]".to_string(),
        Some(v) => v.as_str().ok_or_else(|| ferr("WordPiece unk_token is not a string"))?.to_string(),
    };
    let added = added_pieces(tj)?;
    let vocab = model.get("vocab").and_then(Json::as_object).ok_or_else(|| ferr("tokenizer.json model has no vocab"))?;
    let mut by_id: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
    for (t, id) in vocab {
        let id = id.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr(format!("vocab id of {t:?}")))?;
        if by_id.insert(id, t.clone()).is_some_and(|o| o != *t) {
            return Err(unsup(format!("vocabulary id {id} has two tokens")));
        }
    }
    for a in &added {
        if by_id.insert(a.id, a.content.clone()).is_some_and(|o| o != a.content) {
            return Err(unsup(format!("added token {:?} reuses id {}", a.content, a.id)));
        }
    }
    if by_id.keys().next_back().is_some_and(|&m| m as usize >= vocab_size) {
        return Err(ferr(format!("tokenizer ids reach past vocab_size {vocab_size}")));
    }
    let tc = read_json_opt(&dir.join("tokenizer_config.json"))?;
    let find = |text: &str| by_id.iter().find(|(_, t)| t.as_str() == text).map(|(&id, _)| id);
    let mut unk = find(&unk_tok).or_else(|| cfg_token_id(cfg, "unk_token_id"));
    let mut bos = None;
    let mut sep = None;
    let mut pad = None;
    let mut mask = None;
    let mut eos = None;
    let (add_bos, add_sep) = match tj.get("post_processor").filter(|p| !p.is_null()) {
        None => (false, false),
        Some(pp) => {
            let (pre, suf) = wordpiece_affixes(pp)?;
            if pre.len() > 1 || suf.len() > 1 {
                return Err(unsup("WordPiece post_processor with more than one prefix or suffix token"));
            }
            bos = pre.first().copied();
            sep = suf.first().copied();
            (bos.is_some(), sep.is_some())
        }
    };
    // `add_bos_token` / `add_sep_token` come from the post-processor in tokenizer.json.
    // tokenizer_config.json is not read by `Tokenizer::from_file`.
    fill_id(&mut bos, tc_token(tc.as_ref(), "cls_token").as_deref().and_then(find));
    fill_id(&mut bos, tc_token(tc.as_ref(), "bos_token").as_deref().and_then(find));
    fill_id(&mut bos, cfg_token_id(cfg, "bos_token_id"));
    fill_id(&mut sep, tc_token(tc.as_ref(), "sep_token").as_deref().and_then(find));
    fill_id(&mut sep, cfg_token_id(cfg, "sep_token_id"));
    fill_id(&mut unk, tc_token(tc.as_ref(), "unk_token").as_deref().and_then(find));
    fill_id(&mut pad, tc_token(tc.as_ref(), "pad_token").as_deref().and_then(find));
    fill_id(&mut pad, cfg_token_id(cfg, "pad_token_id"));
    fill_id(&mut mask, tc_token(tc.as_ref(), "mask_token").as_deref().and_then(find));
    fill_id(&mut eos, tc_token(tc.as_ref(), "eos_token").as_deref().and_then(find));
    fill_id(&mut eos, cfg_token_id(cfg, "eos_token_id"));
    let unk = unk.ok_or_else(|| ferr(format!("WordPiece unk_token {unk_tok:?} is not in the vocabulary")))?;
    for id in [Some(unk), bos, sep, pad, mask, eos].into_iter().flatten() {
        if !by_id.contains_key(&id) {
            return Err(ferr(format!("token id {id} is not in the WordPiece vocabulary")));
        }
    }
    let special_control = |id: u32| bos == Some(id) || sep == Some(id) || pad == Some(id) || mask == Some(id) || eos == Some(id);
    let mut types = Vec::with_capacity(vocab_size);
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut stripped_prefix = false;
    for i in 0..vocab_size as u32 {
        let Some(src) = by_id.get(&i) else {
            tokens.push(format!("[PAD{i}]"));
            types.push(TY_UNUSED);
            continue;
        };
        let ty = if i == unk {
            TY_UNKNOWN
        } else if added.iter().any(|a| a.id == i && a.special) || special_control(i) {
            TY_CONTROL
        } else if added.iter().any(|a| a.id == i) {
            TY_USER
        } else {
            TY_NORMAL
        };
        if ty == TY_NORMAL && prefix.is_empty() && !src.starts_with('\u{2581}') {
            return Err(unsup("WordPiece continuing_subword_prefix is empty and a normal piece does not start with ▁"));
        }
        let piece = if ty != TY_NORMAL {
            src.clone()
        } else if !prefix.is_empty() && let Some(rest) = src.strip_prefix(&prefix) && !rest.is_empty() {
            stripped_prefix = true;
            rest.to_string()
        } else if src.starts_with('\u{2581}') {
            src.clone()
        } else {
            format!("\u{2581}{src}")
        };
        tokens.push(piece);
        types.push(ty);
    }
    // `"bert"` is the ## → ▁ conversion. `"wpm"` is a vocabulary that was already phantom-space
    // (or had no continuation prefix to strip). The loader tells the two shapes apart by the ▁.
    let model_name = if stripped_prefix { "bert" } else { "wpm" };
    let (lowercase, strip_accents) = wordpiece_norm_flags(tj.get("normalizer").unwrap_or(&Json::Null))?;
    let clean = wordpiece_clean_spaces(tj)?;
    let mut md = vec![
        ("tokenizer.ggml.model".into(), Value::String(model_name.into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(unk)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(add_bos)),
        ("tokenizer.ggml.add_sep_token".into(), Value::Bool(add_sep)),
        ("tokenizer.ggml.normalizer.lowercase".into(), Value::Bool(lowercase)),
        ("tokenizer.ggml.normalizer.strip_accents".into(), Value::Bool(strip_accents)),
        ("tokenizer.ggml.clean_spaces".into(), Value::Bool(clean)),
    ];
    if let Some(id) = bos {
        md.push(("tokenizer.ggml.bos_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = sep {
        // The GGUF reference spells this key with the 'e' (`wordpiece_load` accepts both).
        md.push((SEP_ID_LEGACY.into(), Value::U32(id)));
    }
    if let Some(id) = eos {
        md.push(("tokenizer.ggml.eos_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = pad {
        md.push(("tokenizer.ggml.padding_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = mask {
        md.push(("tokenizer.ggml.mask_token_id".into(), Value::U32(id)));
    }
    Ok(md)
}

struct UnigramNorm {
    charsmap: Option<Vec<u8>>,
    /// A space-collapse `Replace` (`content` `" "` and regex ` {2,}` or `\s+`).
    remove_extra: bool,
}

/// The GGUF `"t5"` loader applies one precompiled charsmap and `remove_extra_whitespaces`.
/// A null normalizer is kept. A sequence may hold that charsmap and the space-collapse
/// `Replace` together; anything else `Tokenizer::from_file` would apply is refused.
fn unigram_normalizer(n: &Json) -> Result<UnigramNorm> {
    fn space_collapse(n: &Json) -> bool {
        let content = n.get("content").and_then(Json::as_str).unwrap_or("");
        let regex = n.get("pattern").and_then(|p| p.get("Regex")).and_then(Json::as_str);
        content == " " && matches!(regex, Some(" {2,}" | "\\s+"))
    }
    fn walk(n: &Json, out: &mut UnigramNorm) -> Result<()> {
        if n.is_null() {
            return Ok(());
        }
        match n.get("type").and_then(Json::as_str) {
            Some("Precompiled") => match n.get("precompiled_charsmap").and_then(Json::as_str).filter(|s| !s.is_empty()) {
                None => Ok(()),
                Some(b64) => {
                    if out.charsmap.is_some() {
                        return Err(unsup("Unigram normalizer has a second Precompiled charsmap"));
                    }
                    let bytes = crate::tokenizer::decode_base64(b64).map_err(|m| ferr(format!("precompiled_charsmap base64: {m}")))?;
                    if !bytes.is_empty() {
                        out.charsmap = Some(bytes);
                    }
                    Ok(())
                }
            },
            Some("Replace") => {
                if !space_collapse(n) {
                    return Err(unsup("Unigram Replace normalizer (only a space-collapse Replace is converted)"));
                }
                out.remove_extra = true;
                Ok(())
            }
            Some("Sequence") => {
                for item in n.get("normalizers").and_then(Json::as_array).ok_or_else(|| ferr("Sequence normalizer has no normalizers"))? {
                    walk(item, out)?;
                }
                Ok(())
            }
            Some(kind @ ("NFC" | "NFD" | "NFKC" | "NFKD" | "Strip" | "Prepend")) => Err(unsup(format!("Unigram normalizer {kind}"))),
            other => Err(unsup(format!("Unigram normalizer {other:?}"))),
        }
    }
    let mut out = UnigramNorm { charsmap: None, remove_extra: false };
    walk(n, &mut out)?;
    Ok(out)
}

/// `(whitespace_split, add_space_prefix)` from the same pre-tokenizer shapes `unigram.rs` accepts.
fn unigram_space_flags(pt: &Json) -> Result<(bool, bool)> {
    if pt.is_null() {
        return Ok((false, true));
    }
    let mut ws = false;
    let mut add_prefix = true;
    let mut visit = |node: &Json| -> Result<()> {
        match node.get("type").and_then(Json::as_str) {
            Some("WhitespaceSplit") => ws = true,
            Some("Metaspace") => {
                if let Some(r) = node.get("replacement").and_then(Json::as_str) && r != "▁" {
                    return Err(unsup(format!("Unigram Metaspace replacement {r:?} (the GGUF \"t5\" loader escapes spaces as ▁)")));
                }
                if let Some(b) = node.get("add_prefix_space").and_then(Json::as_bool) {
                    add_prefix = b;
                } else if let Some(s) = node.get("prepend_scheme").and_then(Json::as_str) {
                    add_prefix = s != "never";
                }
            }
            other => return Err(unsup(format!("Unigram pre_tokenizer {other:?}"))),
        }
        Ok(())
    };
    if pt.get("type").and_then(Json::as_str) == Some("Sequence") {
        for item in pt.get("pretokenizers").and_then(Json::as_array).ok_or_else(|| ferr("Sequence pretokenizer has no pretokenizers"))? {
            visit(item)?;
        }
    } else {
        visit(pt)?;
    }
    Ok((ws, add_prefix))
}

/// Unigram GGUF metadata (`tokenizer.ggml.model` `"t5"`), the keys `unigram_gguf` reads.
pub(super) fn unigram_metadata(dir: &Path, tj: &Json, vocab_size: usize, cfg: &Json) -> Result<Vec<(String, Value)>> {
    let model = tj.get("model").ok_or_else(|| ferr("tokenizer.json has no model"))?;
    if model.get("byte_fallback").and_then(Json::as_bool) == Some(true) {
        return Err(unsup("Unigram byte_fallback (the GGUF \"t5\" loader has no byte fallback)"));
    }
    let vocab = model.get("vocab").and_then(Json::as_array).ok_or_else(|| ferr("Unigram model.vocab missing"))?;
    if vocab.len() > vocab_size {
        return Err(ferr(format!("Unigram vocab has {} pieces, past vocab_size {vocab_size}", vocab.len())));
    }
    let unk = model.get("unk_id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
    let added = added_pieces(tj)?;
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut scores = Vec::with_capacity(vocab_size);
    let mut padded = vec![false; vocab_size];
    for (idx, entry) in vocab.iter().enumerate() {
        let Some([Json::String(tok), score_j]) = entry.as_array() else {
            return Err(ferr(format!("Unigram vocab[{idx}] must be [string, score]")));
        };
        let score = score_j.as_f64().ok_or_else(|| ferr(format!("Unigram vocab[{idx}] score is not a number")))?;
        if !score.is_finite() {
            return Err(ferr(format!("Unigram vocab[{idx}] score is not finite")));
        }
        tokens.push(tok.clone());
        scores.push(score as f32);
    }
    for a in &added {
        let i = a.id as usize;
        if i >= vocab_size {
            return Err(ferr(format!("added token {:?} id {} is outside vocab_size {vocab_size}", a.content, a.id)));
        }
        if i < tokens.len() {
            if tokens[i] != a.content {
                return Err(unsup(format!("added token {:?} reuses id {}", a.content, a.id)));
            }
        } else {
            while tokens.len() < i {
                let id = tokens.len();
                padded[id] = true;
                tokens.push(format!("[PAD{id}]"));
                scores.push(-10000.0);
            }
            tokens.push(a.content.clone());
            scores.push(0.0);
        }
    }
    while tokens.len() < vocab_size {
        let id = tokens.len();
        padded[id] = true;
        tokens.push(format!("[PAD{id}]"));
        scores.push(-10000.0);
    }
    let tc = read_json_opt(&dir.join("tokenizer_config.json"))?;
    let find = |text: &str| tokens.iter().position(|t| t == text).map(|i| i as u32);
    let mut unk = if (unk as usize) < tokens.len() { Some(unk) } else { None };
    fill_id(&mut unk, tc_token(tc.as_ref(), "unk_token").as_deref().and_then(find));
    fill_id(&mut unk, cfg_token_id(cfg, "unk_token_id"));
    let unk = unk.ok_or_else(|| ferr("Unigram unk_id is outside the vocabulary"))?;
    let mut bos = None;
    let mut eos = None;
    let mut sep = None;
    let mut pad = None;
    let mut mask = None;
    let (mut add_bos, mut add_eos) = (false, false);
    if let Some(pp) = tj.get("post_processor").filter(|p| !p.is_null()) {
        let (pre, suf) = wordpiece_affixes(pp)?;
        if pre.len() > 1 || suf.len() > 1 {
            return Err(unsup("Unigram post_processor with more than one prefix or suffix token"));
        }
        bos = pre.first().copied();
        eos = suf.first().copied();
        add_bos = bos.is_some();
        add_eos = eos.is_some();
        if add_bos && add_eos {
            sep = eos;
        }
    }
    // `add_bos_token` / `add_eos_token` come from the post-processor in tokenizer.json.
    fill_id(&mut bos, tc_token(tc.as_ref(), "cls_token").as_deref().and_then(find));
    fill_id(&mut bos, tc_token(tc.as_ref(), "bos_token").as_deref().and_then(find));
    fill_id(&mut bos, cfg_token_id(cfg, "bos_token_id"));
    fill_id(&mut eos, tc_token(tc.as_ref(), "eos_token").as_deref().and_then(find));
    fill_id(&mut eos, cfg_token_id(cfg, "eos_token_id"));
    fill_id(&mut eos, tc_token(tc.as_ref(), "sep_token").as_deref().and_then(find));
    fill_id(&mut sep, tc_token(tc.as_ref(), "sep_token").as_deref().and_then(find));
    fill_id(&mut sep, cfg_token_id(cfg, "sep_token_id"));
    fill_id(&mut pad, tc_token(tc.as_ref(), "pad_token").as_deref().and_then(find));
    fill_id(&mut pad, cfg_token_id(cfg, "pad_token_id"));
    fill_id(&mut mask, tc_token(tc.as_ref(), "mask_token").as_deref().and_then(find));
    for id in [bos, eos, sep, pad, mask].into_iter().flatten() {
        if (id as usize) >= tokens.len() {
            return Err(ferr(format!("token id {id} is outside the Unigram vocabulary")));
        }
    }
    let special_control = |id: u32| {
        bos == Some(id) || eos == Some(id) || sep == Some(id) || pad == Some(id) || mask == Some(id)
    };
    let mut types = vec![TY_NORMAL; tokens.len()];
    for i in 0..tokens.len() {
        let id = i as u32;
        types[i] = if id == unk {
            TY_UNKNOWN
        } else if added.iter().any(|a| a.id == id && a.special) || special_control(id) {
            TY_CONTROL
        } else if added.iter().any(|a| a.id == id) {
            TY_USER
        } else if padded[i] {
            TY_UNUSED
        } else {
            TY_NORMAL
        };
    }
    let (ws_split, add_prefix) = unigram_space_flags(tj.get("pre_tokenizer").unwrap_or(&Json::Null))?;
    let norm = unigram_normalizer(tj.get("normalizer").unwrap_or(&Json::Null))?;
    let remove_ws = ws_split || norm.remove_extra;
    let charsmap = norm.charsmap;
    let mut md = vec![
        ("tokenizer.ggml.model".into(), Value::String("t5".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(scores))),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(unk)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(add_bos)),
        ("tokenizer.ggml.add_eos_token".into(), Value::Bool(add_eos)),
        ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(add_prefix)),
        ("tokenizer.ggml.remove_extra_whitespaces".into(), Value::Bool(remove_ws)),
    ];
    if let Some(b) = charsmap.filter(|b| !b.is_empty()) {
        md.push(("tokenizer.ggml.precompiled_charsmap".into(), Value::Array(ArrayValue::U8(b))));
    }
    if let Some(id) = bos {
        md.push(("tokenizer.ggml.bos_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = eos {
        md.push(("tokenizer.ggml.eos_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = sep {
        md.push((SEP_ID_LEGACY.into(), Value::U32(id)));
    }
    if let Some(id) = pad {
        md.push(("tokenizer.ggml.padding_token_id".into(), Value::U32(id)));
    }
    if let Some(id) = mask {
        md.push(("tokenizer.ggml.mask_token_id".into(), Value::U32(id)));
    }
    Ok(md)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::keys::SEP_ID_ALIAS;
    use crate::gguf_write::GgufWriter;
    use crate::json;

    fn serialize_md(md: &[(String, Value)]) -> Vec<u8> {
        let mut out = Vec::new();
        let writer = match GgufWriter::new(&mut out, md, Vec::new()) {
            Ok(w) => w,
            Err(e) => panic!("GgufWriter::new failed: {e}"),
        };
        if let Err(e) = writer.finish() {
            panic!("GgufWriter::finish failed: {e}");
        }
        out
    }

    #[test]
    fn encoder_tok_emits_legacy_separator_key_and_byte_identical_gguf() {
        let wp_json = r###"{
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true, "strip_accents": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "##s": 5}},
            "post_processor": {"type": "BertProcessing", "cls": ["[CLS]", 2], "sep": ["[SEP]", 3]},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true},
                {"id": 1, "content": "[UNK]", "special": true},
                {"id": 2, "content": "[CLS]", "special": true},
                {"id": 3, "content": "[SEP]", "special": true}
            ]
        }"###;
        let wp_tj = match json::parse(wp_json) {
            Ok(v) => v,
            Err(e) => panic!("parse wp_json failed: {e}"),
        };
        let wp_md = match wordpiece_metadata(Path::new(""), &wp_tj, 6, &Json::Null) {
            Ok(m) => m,
            Err(e) => panic!("wordpiece_metadata failed: {e}"),
        };
        let wp_expected: Vec<(String, Value)> = vec![
            ("tokenizer.ggml.model".into(), Value::String("bert".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "[PAD]".into(),
                    "[UNK]".into(),
                    "[CLS]".into(),
                    "[SEP]".into(),
                    "\u{2581}hello".into(),
                    "s".into(),
                ])),
            ),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![3, 2, 3, 3, 1, 1]))),
            ("tokenizer.ggml.unknown_token_id".into(), Value::U32(1)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.add_sep_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.normalizer.lowercase".into(), Value::Bool(true)),
            ("tokenizer.ggml.normalizer.strip_accents".into(), Value::Bool(true)),
            ("tokenizer.ggml.clean_spaces".into(), Value::Bool(true)),
            ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
            ("tokenizer.ggml.seperator_token_id".into(), Value::U32(3)),
        ];
        assert!(wp_md.iter().any(|(k, v)| k == "tokenizer.ggml.seperator_token_id" && v == &Value::U32(3)));
        assert!(wp_md.iter().all(|(k, _)| k != SEP_ID_ALIAS));
        assert_eq!(wp_md, wp_expected);
        assert_eq!(serialize_md(&wp_md), serialize_md(&wp_expected));

        let ug_json = r###"{
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                    "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
                }
            },
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 1, "content": "<unk>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "model": {"type": "Unigram", "unk_id": 1, "vocab": [["<s>", 0.0], ["<unk>", 0.0], ["</s>", 0.0], ["▁hello", -1.0]]}
        }"###;
        let ug_tj = match json::parse(ug_json) {
            Ok(v) => v,
            Err(e) => panic!("parse ug_json failed: {e}"),
        };
        let ug_md = match unigram_metadata(Path::new(""), &ug_tj, 4, &Json::Null) {
            Ok(m) => m,
            Err(e) => panic!("unigram_metadata failed: {e}"),
        };
        let ug_expected: Vec<(String, Value)> = vec![
            ("tokenizer.ggml.model".into(), Value::String("t5".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "<s>".into(),
                    "<unk>".into(),
                    "</s>".into(),
                    "▁hello".into(),
                ])),
            ),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![3, 2, 3, 1]))),
            ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.0, 0.0, 0.0, -1.0]))),
            ("tokenizer.ggml.unknown_token_id".into(), Value::U32(1)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.add_eos_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true)),
            ("tokenizer.ggml.remove_extra_whitespaces".into(), Value::Bool(false)),
            ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
            ("tokenizer.ggml.seperator_token_id".into(), Value::U32(2)),
        ];
        assert!(ug_md.iter().any(|(k, v)| k == "tokenizer.ggml.seperator_token_id" && v == &Value::U32(2)));
        assert!(ug_md.iter().all(|(k, _)| k != SEP_ID_ALIAS));
        assert_eq!(ug_md, ug_expected);
        assert_eq!(serialize_md(&ug_md), serialize_md(&ug_expected));
    }
}
