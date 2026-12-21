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
