//! GGUF `tokenizer.ggml.model = "t5"` (the GGUF reference's UGM vocabulary: T5 / Flan-T5 /
//! GTR-T5 encoders, XLM-RoBERTa / BGE-M3 GGUFs): token texts, scores and types, the
//! SentencePiece `precompiled_charsmap`, and the reference's normalisation flags
//! (`add_space_prefix`, `remove_extra_whitespaces`; whitespace escaped as `▁`).
//!
//! Semantics follow the GGUF reference's UGM tokenizer: special tokens (control, unknown,
//! user-defined) are split out first; each plain fragment is normalised prefix by prefix
//! (user-defined token text verbatim, else the charsmap's longest replacement, else one
//! UTF-8 character) with the space rules below, then segmented by the shared Unigram Viterbi
//! (`f64` sums of the `f32` scores; user-defined pieces score `0`; the unknown candidate,
//! `min(normal scores) - 10`, covers a character no single-character piece covers;
//! consecutive unknowns fused). BOS is not added by default, EOS is (`</s>`, id 1).

use super::gguf::{TYPE_CONTROL, TYPE_NORMAL, TYPE_UNKNOWN, TYPE_UNUSED, TYPE_USER_DEFINED, can_overlap, ferr};
use super::unigram::{PrecompiledMap, Unigram};
use super::{AddedToken, Classes, MAX_VOCAB, Tokenizer, byte_chars, unsupported};
use crate::Result;
use crate::gguf::keys::{SEP_ID_ALIAS, SEP_ID_LEGACY};
use crate::gguf::{ArrayValue, Header, Value};
use std::collections::{HashMap, HashSet};

const UNK_PENALTY: f32 = 10.0;

/// The GGUF reference's UGM normalisation of one plain-text fragment.
#[derive(Clone, Debug)]
pub(super) struct GgufNorm {
    charsmap: Option<PrecompiledMap>,
    /// User-defined token texts, longest first (matched verbatim before the charsmap).
    user_defined: Vec<String>,
    add_space_prefix: bool,
    merge_spaces: bool,
}

impl GgufNorm {
    #[cfg(test)]
    pub(super) fn new_for_test(
        charsmap: Option<PrecompiledMap>,
        user_defined: Vec<String>,
        add_space_prefix: bool,
        merge_spaces: bool,
    ) -> Self {
        Self { charsmap, user_defined, add_space_prefix, merge_spaces }
    }

    pub(super) fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// One normalised prefix of `s`: (replacement text, input bytes consumed).
    fn prefix<'a>(&'a self, s: &'a str) -> (&'a str, usize) {
        if let Some(u) = self.user_defined.iter().find(|u| !u.is_empty() && s.starts_with(u.as_str())) {
            return (&s[..u.len()], u.len());
        }
        if let Some((len, rep)) = self.charsmap.as_ref().and_then(|m| m.longest_match(s))
            && len > 0
            && s.is_char_boundary(len)
        {
            return (rep, len);
        }
        let n = s.chars().next().map_or(1, char::len_utf8);
        (&s[..n], n)
    }

    /// Spaces become `▁`; one `▁` before the first non-space run when `add_space_prefix`;
    /// with `remove_extra_whitespaces`, every run of spaces collapses into the `▁` that
    /// starts the next word (leading and trailing spaces dropped).
    pub(super) fn normalize(&self, text: &str) -> String {
        const SPACE: char = '▁';
        let mut out = String::with_capacity(text.len() * 3);
        let (mut prepended, mut in_word) = (false, false);
        let mut i = 0;
        while i < text.len() {
            let (rep, used) = self.prefix(&text[i..]);
            for c in rep.chars() {
                if c != ' ' {
                    if !in_word {
                        in_word = true;
                        if (self.add_space_prefix && !prepended) || self.merge_spaces {
                            out.push(SPACE);
                            prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    in_word = false;
                    if !self.merge_spaces {
                        out.push(SPACE);
                    }
                }
            }
            let adv = if used > 0 && text.is_char_boundary(i + used) {
                used
            } else {
                text[i..].chars().next().map_or(text.len() - i, char::len_utf8)
            };
            i += adv;
        }
        out
    }
}

/// `tokenizer.ggml.add_bos_token` for a `"t5"` vocabulary (default false): `Ok(None)` when
/// the file is not a `"t5"` vocabulary, else `Ok(Some(bos))`.
pub(super) fn gguf_bos(h: &Header) -> Result<Option<Option<u32>>> {
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
    if get("tokenizer.ggml.model").and_then(Value::as_str) != Some("t5") {
        return Ok(None);
    }
    let add_bos = match get("tokenizer.ggml.add_bos_token") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| ferr("tokenizer.ggml.add_bos_token must be a bool"))?,
    };
    if !add_bos {
        return Ok(Some(None));
    }
    let n = get("tokenizer.ggml.tokens").and_then(Value::as_array).map_or(0, ArrayValue::len);
    match get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok()) {
        Some(id) if (id as usize) < n => Ok(Some(Some(id))),
        _ => Err(ferr("tokenizer.ggml.add_bos_token = true without a BOS id inside the vocabulary")),
    }
}

/// Build the tokenizer of a GGUF `"t5"` vocabulary; `Ok(None)` for any other model.
pub(super) fn from_gguf_header(h: &Header) -> Result<Option<Tokenizer>> {
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v);
    if get("tokenizer.ggml.model").and_then(Value::as_str) != Some("t5") {
        return Ok(None);
    }
    let flag = |k: &str, default: bool| -> Result<bool> {
        get(k).map_or(Ok(default), |v| v.as_bool().ok_or_else(|| ferr(format!("{k} must be a bool"))))
    };
    let id_key = |k: &str, default: u32| -> Result<u32> {
        get(k).map_or(Ok(default), |v| v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| ferr(format!("{k} must be a token id"))))
    };
    let tokens = get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(ArrayValue::as_strings).ok_or_else(|| ferr("tokenizer.ggml.tokens must be an array of strings"))?;
    let n = tokens.len();
    if n == 0 || n > MAX_VOCAB {
        return Err(ferr(format!("{n} tokens (1 to {MAX_VOCAB} supported)")));
    }
    let types: Vec<i32> = match get("tokenizer.ggml.token_type") {
        None => vec![TYPE_NORMAL; n],
        Some(v) => v.as_array().and_then(ArrayValue::as_i32s).filter(|t| t.len() == n).ok_or_else(|| ferr("tokenizer.ggml.token_type must be an i32 per token"))?.to_vec(),
    };
    let scores: Vec<f32> = match get("tokenizer.ggml.scores") {
        None => vec![0.0; n],
        Some(v) => v.as_array().and_then(ArrayValue::as_f32s).filter(|s| s.len() == n).ok_or_else(|| ferr("tokenizer.ggml.scores must be an f32 per token"))?.to_vec(),
    };
    if let Some((idx, &bad)) = scores.iter().enumerate().find(|(_, s)| !s.is_finite()) {
        return Err(ferr(format!("tokenizer.ggml.scores[{idx}] is non-finite ({bad})")));
    }
    let charsmap = match get("tokenizer.ggml.precompiled_charsmap") {
        None => None,
        Some(v) => {
            let bytes: Vec<u8> = match v.as_array() {
                Some(ArrayValue::U8(b)) => b.clone(),
                Some(ArrayValue::I8(b)) => b.iter().map(|&x| x.to_ne_bytes()[0]).collect(),
                _ => return Err(ferr("tokenizer.ggml.precompiled_charsmap must be an array of bytes")),
            };
            if bytes.is_empty() { None } else { Some(PrecompiledMap::from_bytes(&bytes)?) }
        }
    };
    if flag("tokenizer.ggml.treat_whitespace_as_suffix", false)? || !flag("tokenizer.ggml.escape_whitespaces", true)? {
        return Err(unsupported("GGUF \"t5\" tokenizer: treat_whitespace_as_suffix / escape_whitespaces = false are not modelled"));
    }

    // pieces the Viterbi may use: normal, user-defined (score 0) and unused tokens; the unknown
    // score from the normal tokens' minimum (f32, as the reference)
    let mut pieces: HashMap<String, (u32, f64)> = HashMap::with_capacity(n);
    let mut min_score = f32::MAX;
    for (i, t) in tokens.iter().enumerate() {
        let ty = types[i];
        if ty == TYPE_NORMAL {
            min_score = min_score.min(scores[i]);
        }
        if matches!(ty, TYPE_NORMAL | TYPE_USER_DEFINED | TYPE_UNUSED) && !t.is_empty() {
            let score = if ty == TYPE_USER_DEFINED { 0.0 } else { f64::from(scores[i]) };
            pieces.insert(t.clone(), (i as u32, score)); // a repeated text keeps its last id
        }
    }
    let unk_id = id_key("tokenizer.ggml.unknown_token_id", 2)?;
    if unk_id as usize >= n {
        return Err(ferr("tokenizer.ggml.unknown_token_id outside the vocabulary"));
    }
    let mut user_defined: Vec<String> = (0..n).filter(|&i| types[i] == TYPE_USER_DEFINED).map(|i| tokens[i].clone()).filter(|t| !t.is_empty()).collect();
    user_defined.sort_by_key(|t| std::cmp::Reverse(t.len()));
    let norm = GgufNorm {
        charsmap,
        user_defined,
        add_space_prefix: flag("tokenizer.ggml.add_space_prefix", false)?,
        merge_spaces: flag("tokenizer.ggml.remove_extra_whitespaces", false)?,
    };
    let unigram = Unigram::from_gguf_parts(pieces, unk_id, f64::from(min_score - UNK_PENALTY), norm);

    // special tokens split out before normalisation, longest first (ties by id)
    let mut added = vec![];
    for (i, t) in tokens.iter().enumerate() {
        if matches!(types[i], TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN) && !t.is_empty() {
            let (lstrip, rstrip) = (false, false);
            added.push(AddedToken { content: t.clone(), match_content: t.clone(), id: i as u32, normalized: false, lstrip, rstrip, user_defined: types[i] == TYPE_USER_DEFINED });
        }
    }
    added.sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
    for group in added.chunk_by(|a, b| a.content.len() == b.content.len()) {
        for (x, a) in group.iter().enumerate() {
            if let Some(b) = group[x + 1..].iter().find(|b| a.content == b.content || can_overlap(a.content.as_bytes(), b.content.as_bytes())) {
                return Err(unsupported(format!("special tokens {:?} ({}) and {:?} ({}) can overlap; the GGUF reference's order between them is unspecified", a.content, a.id, b.content, b.id)));
            }
        }
    }
    let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
    for (i, t) in added.iter().enumerate() {
        added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
    }
    let bos = gguf_bos(h)?.flatten();
    let eos = id_key("tokenizer.ggml.eos_token_id", 1)?;
    let add_eos = flag("tokenizer.ggml.add_eos_token", true)?;
    if add_eos && eos as usize >= n {
        return Err(ferr("EOS token id outside the vocabulary"));
    }
    let opt_id = |k: &str| -> Result<Option<u32>> {
        match get(k) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .map(Some)
                .ok_or_else(|| ferr(format!("{k} must be a token id"))),
        }
    };
    let in_vocab = |id: Option<u32>| id.filter(|&i| (i as usize) < n);
    let sep = in_vocab(opt_id(SEP_ID_LEGACY)?)
        .or(in_vocab(opt_id(SEP_ID_ALIAS)?))
        .or(if add_eos { Some(eos) } else { None });
    let arch = get("general.architecture").and_then(Value::as_str);
    let pair = super::pair::gguf_encoder_pair(arch, bos, sep);
    let bc = byte_chars();
    let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    Ok(Some(Tokenizer {
        instance_id: super::next_tokenizer_id(),
        vocab: tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect(),
        id_to_token: tokens.iter().map(|t| Some(t.clone())).collect(),
        merges: HashMap::new(),
        byte_ids: [None; 256],
        ignore_merges: false,
        nfc: false,
        split: None,
        classes: Classes::GgufRef,
        special_order: Some((0..added.len()).collect()),
        verbatim_ids: added.iter().map(|t| t.id).collect(),
        add_prefix_space: false,
        byte_level_regex: false,
        added,
        added_by_first,
        raw_added_by_first: HashMap::new(),
        norm_added_by_first: HashMap::new(),
        special_ids: (0..n as u32).filter(|&i| matches!(types[i as usize], TYPE_CONTROL | TYPE_UNKNOWN)).collect(),
        empty_ids: (0..n as u32).filter(|&i| types[i as usize] == TYPE_UNUSED).collect::<HashSet<u32>>(),
        byte_chars: bc,
        char_bytes,
        prefix: bos.into_iter().collect(),
        suffix: if add_eos { vec![eos] } else { vec![] },
        pair,
        bos,
        spm_bpe: None,
        wordpiece: None,
        unigram: Some(unigram),
        chat_meta: super::gguf::extract_gguf_chat_meta(h, tokens),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::json;

    /// Build a SentencePiece Darts double-array trie blob matching the single byte `[0xC3]` -> `""`.
    /// On `"é"` (`[0xC3, 0xA9]`), byte offset 1 is mid-codepoint.
    fn mid_utf8_single_byte_trie() -> PrecompiledMap {
        let mut trie = vec![0u32; 196];
        // Root node 0 has offset 0, so byte 0xC3 transitions to node_pos = 0 ^ 0 ^ 0xC3 = 195.
        // Node 195 carries label 0xC3, has_leaf = 1, offset = 1 -> leaf_pos = 195 ^ 1 = 194 (value 0).
        trie[195] = (1u32 << 10) | (1u32 << 8) | 0xC3;
        trie[194] = 0;

        let trie_bytes = (trie.len() * 4) as u32;
        let mut raw = Vec::with_capacity(4 + trie.len() * 4 + 1);
        raw.extend_from_slice(&trie_bytes.to_le_bytes());
        for u in trie {
            raw.extend_from_slice(&u.to_le_bytes());
        }
        raw.push(0); // NUL-terminated empty replacement at offset 0

        match PrecompiledMap::from_bytes(&raw) {
            Ok(m) => m,
            Err(e) => panic!("failed to build synthetic PrecompiledMap: {e}"),
        }
    }

    /// Build a trie matching BOTH valid `[0xC3, 0xA9]` -> `"e"` AND mid-codepoint
    /// `[0xC3, 0xA9, 0xC3]` -> `"X"`.
    fn valid_plus_mid_utf8_trie() -> PrecompiledMap {
        let mut trie = vec![0u32; 256];
        trie[195] = (1u32 << 10) | 0xC3;
        trie[107] = (2u32 << 10) | (1u32 << 8) | 0xA9;
        trie[105] = 0;
        trie[170] = (1u32 << 10) | (1u32 << 8) | 0xC3;
        trie[171] = 2;

        let trie_bytes = (trie.len() * 4) as u32;
        let mut raw = Vec::with_capacity(4 + trie.len() * 4 + 4);
        raw.extend_from_slice(&trie_bytes.to_le_bytes());
        for u in trie {
            raw.extend_from_slice(&u.to_le_bytes());
        }
        raw.extend_from_slice(b"e\0X\0");

        match PrecompiledMap::from_bytes(&raw) {
            Ok(m) => m,
            Err(e) => panic!("failed to build synthetic PrecompiledMap: {e}"),
        }
    }

    #[test]
    fn precompiled_and_gguf_norm_reject_mid_utf8_trie_matches_without_panic() {
        let map = mid_utf8_single_byte_trie();
        assert_eq!(map.normalize("é"), "é");
        assert_eq!(map.normalize("café!"), "café!");

        let gguf_norm = GgufNorm::new_for_test(Some(map), Vec::new(), true, true);
        assert_eq!(gguf_norm.normalize("é"), "▁é");
        assert_eq!(gguf_norm.normalize("café ok"), "▁café▁ok");

        let mixed = valid_plus_mid_utf8_trie();
        assert_eq!(mixed.normalize("éé"), "ee");
        let gguf_mixed = GgufNorm::new_for_test(Some(mixed), Vec::new(), false, false);
        assert_eq!(gguf_mixed.normalize("éé"), "ee");
    }

    fn synthetic_t5_header(scores: Vec<f32>) -> Header {
        Header {
            version: 3,
            alignment: 32,
            data_start: 0,
            metadata: vec![
                ("tokenizer.ggml.model".into(), Value::String("t5".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Value::Array(ArrayValue::String(vec![
                        "<pad>".into(),
                        "</s>".into(),
                        "<unk>".into(),
                        "▁hello".into(),
                        "▁world".into(),
                    ])),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array(ArrayValue::I32(vec![3, 3, 2, 1, 1])),
                ),
                (
                    "tokenizer.ggml.scores".into(),
                    Value::Array(ArrayValue::F32(scores)),
                ),
                ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true)),
            ],
            tensors: Vec::new(),
        }
    }

    #[test]
    fn gguf_t5_unigram_rejects_non_finite_scores_with_format_error() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let h = synthetic_t5_header(vec![0.0, 0.0, 0.0, bad, -1.0]);
            match from_gguf_header(&h) {
                Err(Error::Format(msg)) => {
                    assert!(
                        msg.contains("non-finite"),
                        "expected non-finite diagnostic for {bad}, got {msg:?}"
                    );
                }
                other => {
                    panic!("expected Err(Error::Format) for score {bad}, got {:?}", other.err());
                }
            }
        }

        // Control: finite scores load and segment cleanly (not collapsed to [unk_id]).
        let ok_h = synthetic_t5_header(vec![0.0, 0.0, 0.0, -1.0, -2.0]);
        let tok = match from_gguf_header(&ok_h) {
            Ok(Some(t)) => t,
            Ok(None) => panic!("expected Some(Tokenizer) for t5 header"),
            Err(e) => panic!("expected finite t5 header to load, got {e}"),
        };
        let ids = match tok.encode("hello world", true) {
            Ok(v) => v,
            Err(e) => panic!("encode failed: {e}"),
        };
        assert_eq!(ids, vec![3, 4, 1]);
    }

    #[test]
    fn hf_unigram_rejects_non_finite_score_with_format_error() {
        let raw = r#"{
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["a", 1e400]]
            }
        }"#;
        let parsed = match json::parse(raw) {
            Ok(v) => v,
            Err(e) => panic!("json parse failed: {e}"),
        };
        assert!(matches!(Unigram::from_hf_json(&parsed), Err(Error::Format(_))));

        let ok_raw = r#"{
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["▁hi", -1.0]]
            }
        }"#;
        let ok_parsed = match json::parse(ok_raw) {
            Ok(v) => v,
            Err(e) => panic!("json parse failed: {e}"),
        };
        assert!(matches!(Unigram::from_hf_json(&ok_parsed), Ok(Some(_))));
    }

    fn roberta_t5_header(extra: Vec<(&str, Value)>) -> Header {
        let mut metadata = vec![
            ("general.architecture".into(), Value::String("xlm-roberta".into())),
            ("tokenizer.ggml.model".into(), Value::String("t5".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "<s>".into(),
                    "</s>".into(),
                    "<unk>".into(),
                    "▁hello".into(),
                    "▁world".into(),
                    "<sep_legacy>".into(),
                    "<sep_alias>".into(),
                ])),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(ArrayValue::I32(vec![3, 3, 2, 1, 1, 3, 3])),
            ),
            (
                "tokenizer.ggml.scores".into(),
                Value::Array(ArrayValue::F32(vec![0.0, 0.0, 0.0, -1.0, -2.0, 0.0, 0.0])),
            ),
            ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(true)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
            ("tokenizer.ggml.add_eos_token".into(), Value::Bool(true)),
        ];
        for (k, v) in extra {
            metadata.retain(|(key, _)| key != k);
            metadata.push((k.to_string(), v));
        }
        Header { version: 3, alignment: 32, data_start: 0, metadata, tensors: Vec::new() }
    }

    fn load_t5(h: &Header) -> Tokenizer {
        match from_gguf_header(h) {
            Ok(Some(t)) => t,
            Ok(None) => panic!("expected Some(Tokenizer) for t5 header"),
            Err(e) => panic!("expected t5 header to load, got {e}"),
        }
    }

    #[test]
    fn gguf_unigram_separator_key_variants_and_eager_alias_validation() {
        // Legacy-only.
        let legacy = load_t5(&roberta_t5_header(vec![(SEP_ID_LEGACY, Value::U32(5))]));
        assert_eq!(legacy.encode_pair("hello", "world").ok(), Some((vec![0, 3, 5, 5, 4, 5], vec![0; 6])));
        assert_eq!(legacy.chat_meta().sep_token.as_deref(), Some("<sep_legacy>"));

        // Alias-only.
        let alias = load_t5(&roberta_t5_header(vec![(SEP_ID_ALIAS, Value::U32(6))]));
        assert_eq!(alias.encode_pair("hello", "world").ok(), Some((vec![0, 3, 6, 6, 4, 6], vec![0; 6])));
        assert_eq!(alias.chat_meta().sep_token.as_deref(), Some("<sep_alias>"));

        // Both conflicting: legacy wins.
        let both = load_t5(&roberta_t5_header(vec![
            (SEP_ID_LEGACY, Value::U32(5)),
            (SEP_ID_ALIAS, Value::U32(6)),
        ]));
        assert_eq!(both.encode_pair("hello", "world").ok(), Some((vec![0, 3, 5, 5, 4, 5], vec![0; 6])));
        assert_eq!(both.chat_meta().sep_token.as_deref(), Some("<sep_legacy>"));

        // Malformed alias: Unigram validates alias eagerly via `.or(in_vocab(opt_id(SEP_ID_ALIAS)?))`,
        // both when legacy is absent and when legacy is present.
        let bad_alias = from_gguf_header(&roberta_t5_header(vec![(SEP_ID_ALIAS, Value::Bool(true))]));
        assert!(matches!(bad_alias, Err(Error::Format(ref m)) if m.contains(SEP_ID_ALIAS)));

        let legacy_plus_bad_alias = from_gguf_header(&roberta_t5_header(vec![
            (SEP_ID_LEGACY, Value::U32(5)),
            (SEP_ID_ALIAS, Value::Bool(true)),
        ]));
        assert!(matches!(legacy_plus_bad_alias, Err(Error::Format(ref m)) if m.contains(SEP_ID_ALIAS)));

        let bad_legacy = from_gguf_header(&roberta_t5_header(vec![(SEP_ID_LEGACY, Value::Bool(true))]));
        assert!(matches!(bad_legacy, Err(Error::Format(ref m)) if m.contains(SEP_ID_LEGACY)));

        // Absent keys: fall back to eos_token_id when add_eos_token is true, else None (pair unsupported).
        let absent_with_eos = load_t5(&roberta_t5_header(vec![]));
        assert_eq!(absent_with_eos.encode_pair("hello", "world").ok(), Some((vec![0, 3, 1, 1, 4, 1], vec![0; 6])));
        assert_eq!(absent_with_eos.chat_meta().sep_token, None);

        let absent_no_eos = load_t5(&roberta_t5_header(vec![("tokenizer.ggml.add_eos_token", Value::Bool(false))]));
        assert!(matches!(absent_no_eos.encode_pair("hello", "world"), Err(Error::Unsupported(_))));
        assert_eq!(absent_no_eos.chat_meta().sep_token, None);
    }
}
