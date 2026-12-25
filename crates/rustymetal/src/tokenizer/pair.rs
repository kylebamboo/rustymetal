//! Query–document pair layout for [`Tokenizer::encode_pair`].
//!
//! BertProcessing and a GGUF `bert` architecture: `[cls] query [sep] document [sep]`,
//! token types 0 then 1. RobertaProcessing and a GGUF `roberta` / `xlm-roberta`
//! architecture: `[cls] query [sep] [sep] document [sep]`, token types all 0.
//! TemplateProcessing walks `pair` and keeps each item's `type_id`. No pair form is
//! [`crate::Error::Unsupported`]. The layout comes from the post-processor or
//! `general.architecture`, never from the vocabulary strings.

use super::Tokenizer;
use crate::{Error, Result};

#[derive(Clone, Debug)]
pub(super) enum PairSide {
    Query,
    Document,
}

#[derive(Clone, Debug)]
pub(super) enum PairPiece {
    Ids { token_ids: Vec<u32>, type_id: u32 },
    Text { side: PairSide, type_id: u32 },
}

#[derive(Clone, Debug)]
pub(super) enum PairTemplate {
    None,
    Pieces(Vec<PairPiece>),
}

#[derive(Clone, Debug)]
pub(super) struct SequenceWrap {
    pub prefix: Vec<u32>,
    pub suffix: Vec<u32>,
    pub pair: PairTemplate,
}

impl SequenceWrap {
    pub(super) fn none() -> Self {
        Self { prefix: vec![], suffix: vec![], pair: PairTemplate::None }
    }
}

pub(super) fn validate_post_processor_ids(wrap: &SequenceWrap, id_to_token: &[Option<String>]) -> Result<()> {
    let pieces = match &wrap.pair {
        PairTemplate::None => &[],
        PairTemplate::Pieces(pieces) => pieces.as_slice(),
    };
    let pair_ids = pieces.iter().flat_map(|piece| match piece {
        PairPiece::Ids { token_ids, .. } => token_ids.as_slice(),
        PairPiece::Text { .. } => &[],
    });
    for &id in wrap.prefix.iter().chain(&wrap.suffix).chain(pair_ids) {
        if id_to_token.get(id as usize).and_then(Option::as_deref).is_none() {
            return Err(Error::Format(format!("post_processor token id {id} not in vocabulary")));
        }
    }
    Ok(())
}

pub(super) fn merge_pair(left: PairTemplate, right: PairTemplate) -> PairTemplate {
    match (left, right) {
        (PairTemplate::None, other) => other,
        (other, PairTemplate::None) => other,
        (PairTemplate::Pieces(mut a), PairTemplate::Pieces(b)) => {
            a.extend(b);
            PairTemplate::Pieces(a)
        }
    }
}

pub(super) fn bert_pieces(cls: u32, sep: u32) -> PairTemplate {
    PairTemplate::Pieces(vec![
        PairPiece::Ids { token_ids: vec![cls], type_id: 0 },
        PairPiece::Text { side: PairSide::Query, type_id: 0 },
        PairPiece::Ids { token_ids: vec![sep], type_id: 0 },
        PairPiece::Text { side: PairSide::Document, type_id: 1 },
        PairPiece::Ids { token_ids: vec![sep], type_id: 1 },
    ])
}

pub(super) fn roberta_pieces(cls: u32, sep: u32) -> PairTemplate {
    PairTemplate::Pieces(vec![
        PairPiece::Ids { token_ids: vec![cls], type_id: 0 },
        PairPiece::Text { side: PairSide::Query, type_id: 0 },
        PairPiece::Ids { token_ids: vec![sep], type_id: 0 },
        PairPiece::Ids { token_ids: vec![sep], type_id: 0 },
        PairPiece::Text { side: PairSide::Document, type_id: 0 },
        PairPiece::Ids { token_ids: vec![sep], type_id: 0 },
    ])
}

/// GGUF has no post-processor. `bert` uses the Bert pair; `roberta` and `xlm-roberta`
/// use the Roberta pair. Any other architecture, or a missing CLS/SEP id, has no pair.
pub(super) fn gguf_encoder_pair(arch: Option<&str>, cls: Option<u32>, sep: Option<u32>) -> PairTemplate {
    let Some((cls, sep)) = cls.zip(sep) else {
        return PairTemplate::None;
    };
    match arch {
        Some("bert") => bert_pieces(cls, sep),
        Some("roberta" | "xlm-roberta") => roberta_pieces(cls, sep),
        _ => PairTemplate::None,
    }
}

impl Tokenizer {
    /// Encode `(query, document)` as one sequence plus token type ids.
    ///
    /// Text on each side is tokenized with `add_special_tokens = false`. The pair
    /// template supplies CLS/SEP (or the template's specials) and the type ids.
    pub fn encode_pair(&self, query: &str, document: &str) -> Result<(Vec<u32>, Vec<u32>)> {
        let PairTemplate::Pieces(pieces) = &self.pair else {
            return Err(Error::Unsupported("tokenizer has no pair template".into()));
        };
        let query_ids = self.encode_with(query, false, true)?;
        let document_ids = self.encode_with(document, false, true)?;
        let mut ids = Vec::new();
        let mut types = Vec::new();
        for piece in pieces {
            let (span, type_id) = match piece {
                PairPiece::Ids { token_ids, type_id } => (token_ids.as_slice(), *type_id),
                PairPiece::Text { side, type_id } => {
                    let span = match side {
                        PairSide::Query => query_ids.as_slice(),
                        PairSide::Document => document_ids.as_slice(),
                    };
                    (span, *type_id)
                }
            };
            ids.extend_from_slice(span);
            types.extend(std::iter::repeat_n(type_id, span.len()));
        }
        Ok((ids, types))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    const WORDPIECE: &str = r#""model":{"type":"WordPiece","vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2}}"#;
    const BPE: &str = r#"
        "model":{"type":"BPE","vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2},"merges":[]},
        "pre_tokenizer":{"type":"ByteLevel"},
        "decoder":{"type":"ByteLevel"}"#;
    const UNIGRAM: &str = r#""model":{"type":"Unigram","vocab":[["[UNK]",0],["[CLS]",0],["[SEP]",0]]}"#;

    fn load(model_fields: &str, processor: &str) -> Result<Tokenizer> {
        let fixture = format!(
            r#"{{
                {model_fields},
                "added_tokens":[{{"id":101,"content":"[ADDED]","special":true}}],
                "post_processor":{processor}
            }}"#
        );
        Tokenizer::from_json(&json::parse(&fixture)?)
    }

    fn assert_missing_id(result: Result<Tokenizer>, id: u32) {
        match result {
            Err(Error::Format(message)) => assert_eq!(message, format!("post_processor token id {id} not in vocabulary")),
            Err(error) => panic!("expected a format error for token ID {id}, got {error:?}"),
            Ok(_) => panic!("loaded tokenizer with missing post-processor token ID {id}"),
        }
    }

    #[test]
    fn wordpiece_bert_rejects_missing_cls_and_sep_ids() -> Result<()> {
        let processor = |cls, sep| format!(r#"{{"type":"BertProcessing","cls":["[CLS]",{cls}],"sep":["[SEP]",{sep}]}}"#);
        assert_eq!(load(WORDPIECE, &processor(1, 2))?.encode_pair("", "")?.0, [1, 2, 2]);
        assert_missing_id(load(WORDPIECE, &processor(999, 2)), 999);
        assert_missing_id(load(WORDPIECE, &processor(1, 999)), 999);
        Ok(())
    }

    #[test]
    fn bpe_roberta_rejects_missing_cls_and_sep_ids() -> Result<()> {
        let processor = |cls, sep| format!(r#"{{"type":"RobertaProcessing","cls":["[CLS]",{cls}],"sep":["[SEP]",{sep}]}}"#);
        assert_eq!(load(BPE, &processor(1, 2))?.encode_pair("", "")?.0, [1, 2, 2, 2]);
        // These IDs are inside the vector but were never assigned a token.
        assert_missing_id(load(BPE, &processor(99, 2)), 99);
        assert_missing_id(load(BPE, &processor(1, 99)), 99);
        Ok(())
    }

    fn template_processor(prefix: u32, suffix: u32, pair: u32) -> String {
        format!(
            r#"{{
                "type":"TemplateProcessing",
                "single":[
                    {{"SpecialToken":{{"id":"prefix","type_id":0}}}},
                    {{"Sequence":{{"id":"A","type_id":0}}}},
                    {{"SpecialToken":{{"id":"suffix","type_id":0}}}}
                ],
                "pair":[
                    {{"Sequence":{{"id":"A","type_id":0}}}},
                    {{"SpecialToken":{{"id":"pair","type_id":1}}}},
                    {{"Sequence":{{"id":"B","type_id":1}}}}
                ],
                "special_tokens":{{
                    "prefix":{{"ids":[{prefix}]}},
                    "suffix":{{"ids":[{suffix}]}},
                    "pair":{{"ids":[1,{pair}]}}
                }}
            }}"#
        )
    }

    #[test]
    fn template_rejects_missing_single_prefix_and_suffix_ids() {
        assert_missing_id(load(BPE, &template_processor(99, 2, 2)), 99);
        assert_missing_id(load(BPE, &template_processor(1, 99, 2)), 99);
    }

    #[test]
    fn template_rejects_missing_pair_only_id() {
        assert_missing_id(load(BPE, &template_processor(1, 2, 99)), 99);
    }

    #[test]
    fn unigram_rejects_missing_post_processor_id() {
        assert_missing_id(load(UNIGRAM, &template_processor(1, 2, 999)), 999);
    }

    #[test]
    fn hf_loaders_accept_sparse_added_token_ids_in_post_processors() -> Result<()> {
        let processor = template_processor(101, 2, 101);
        for model in [WORDPIECE, BPE, UNIGRAM] {
            let tokenizer = load(model, &processor)?;
            assert_eq!(tokenizer.id_to_token(99), None);
            assert_eq!(tokenizer.id_to_token(101), Some("[ADDED]"));
            assert_eq!(tokenizer.encode("", true)?, [101, 2]);
            assert_eq!(tokenizer.encode_pair("", "")?, (vec![1, 101], vec![1, 1]));
        }
        Ok(())
    }
}
