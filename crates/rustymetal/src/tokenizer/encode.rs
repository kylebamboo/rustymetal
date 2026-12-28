use super::{Tokenizer, unsupported};
use crate::{Error, Result};

/// Final prompt IDs. Bounded callers reserve before writing and never request capacity
/// beyond their limit, including the slack in geometric growth.
#[derive(Default)]
pub(super) struct PromptIds {
    ids: Vec<u32>,
    bound: Option<(usize, fn() -> Error)>,
}

impl PromptIds {
    pub(super) fn push(&mut self, id: u32) -> Result<()> {
        self.reserve(1)?;
        self.ids.push(id);
        Ok(())
    }

    pub(super) fn extend(&mut self, ids: impl Iterator<Item = u32> + Clone) -> Result<()> {
        if self.bound.is_some() {
            self.reserve(ids.clone().count())?;
        }
        self.ids.extend(ids);
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }

    pub(super) fn truncate(&mut self, len: usize) {
        self.ids.truncate(len);
    }

    pub(super) fn is_full(&self) -> bool {
        self.bound.is_some_and(|(max, _)| self.ids.len() == max)
    }

    pub(super) fn reserve(&mut self, additional: usize) -> Result<()> {
        let Some((max, overflow)) = self.bound else {
            return Ok(());
        };
        let required = self
            .ids
            .len()
            .checked_add(additional)
            .filter(|&n| n <= max)
            .ok_or_else(overflow)?;
        let capacity = self.ids.capacity();
        if required > capacity {
            let target = required.max(capacity.saturating_mul(2).max(4).min(max));
            self.ids
                .try_reserve_exact(target - self.ids.len())
                .map_err(|_| Error::Allocation {
                    bytes: target.saturating_mul(size_of::<u32>()),
                })?;
        }
        Ok(())
    }
}

impl Tokenizer {
    /// Token ids of `text`. With `add_special_tokens`, the post-processor's template
    /// (e.g. a BOS token) is applied. Applies UAX #15 NFC normalisation when the tokenizer
    /// specifies an NFC normalizer. Special tokens written in the text are recognised
    /// (`encode_with(text, add_special_tokens, true)`).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.encode_with(text, add_special_tokens, true)
    }

    /// [`Tokenizer::encode`] with the GGUF reference's `parse_special` switch.
    /// With `parse_special` (what `encode` does), every special token written in the text is
    /// split out as its id. Without it, only user-defined tokens are (the GGUF reference's
    /// `tokenizer_st_partition` skips control and unknown tokens), so text such as
    /// `<|endoftext|>` is tokenised as plain text, as the reference perplexity tool and
    /// the reference tokenizer's `--no-parse-special` do. `parse_special = false` is defined for GGUF
    /// tokenizers only; a tokenizer.json gives `Error::Unsupported`.
    pub fn encode_with(
        &self,
        text: &str,
        add_special_tokens: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>> {
        self.encode_into(
            text,
            add_special_tokens,
            parse_special,
            PromptIds::default(),
        )
    }

    pub(crate) fn encode_with_limit(
        &self,
        text: &str,
        add_special_tokens: bool,
        max_ids: usize,
        overflow: fn() -> Error,
    ) -> Result<Vec<u32>> {
        self.encode_into(
            text,
            add_special_tokens,
            true,
            PromptIds {
                ids: Vec::new(),
                bound: Some((max_ids, overflow)),
            },
        )
    }

    fn encode_into(
        &self,
        text: &str,
        add_special_tokens: bool,
        parse_special: bool,
        mut ids: PromptIds,
    ) -> Result<Vec<u32>> {
        if add_special_tokens {
            ids.extend(self.prefix.iter().copied())?;
        }
        if let Some(order) = &self.special_order {
            let order: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&k| parse_special || self.added[k].user_defined)
                .collect();
            for (n, frag) in self.split_specials(text, &order).into_iter().enumerate() {
                match frag {
                    Ok(id) => ids.push(id)?,
                    Err(t) => {
                        if let Some(wp) = &self.wordpiece {
                            wp.encode_plain(&wp.normalize(t), &self.vocab, &mut ids)?;
                        } else if let Some(spm) = &self.spm_bpe {
                            spm.encode_plain_at(t, &self.vocab, &mut ids, n == 0)?;
                        } else {
                            self.encode_plain(t, &mut ids)?;
                        }
                    }
                }
            }
            if add_special_tokens {
                ids.extend(self.suffix.iter().copied())?;
            }
            return Ok(ids.ids);
        }
        if !parse_special {
            return Err(unsupported(
                "parse_special = false (GGUF reference semantics) needs a GGUF tokenizer",
            ));
        }
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < bytes.len() {
            let hit = self.raw_added_by_first.get(&bytes[i]).and_then(|c| {
                c.iter()
                    .map(|&k| &self.added[k])
                    .find(|t| bytes[i..].starts_with(t.content.as_bytes()))
            });
            match hit {
                Some(t) => {
                    let seg = if t.lstrip {
                        text[start..i].trim_end()
                    } else {
                        &text[start..i]
                    };
                    self.encode_segment(seg, &mut ids)?;
                    ids.push(t.id)?;
                    i += t.content.len();
                    if t.rstrip {
                        while let Some(c) = text[i..].chars().next().filter(|c| c.is_whitespace()) {
                            i += c.len_utf8();
                        }
                    }
                    start = i;
                }
                None => i += 1,
            }
        }
        self.encode_segment(&text[start..], &mut ids)?;
        if add_special_tokens {
            ids.extend(self.suffix.iter().copied())?;
        }
        Ok(ids.ids)
    }

    /// The GGUF reference's special-token splitting: for each token in `order`, every (leftmost,
    /// non-overlapping) occurrence in the remaining text fragments is split out. Fragments
    /// in order: `Ok(id)` for a token, `Err(text)` for non-empty plain text.
    fn split_specials<'t>(
        &self,
        text: &'t str,
        order: &[usize],
    ) -> Vec<std::result::Result<u32, &'t str>> {
        if text.is_empty() {
            return vec![];
        }
        // 256-bit byte-presence pre-filter: skips special tokens whose first/last byte cannot
        // appear in `text` without scanning the full prompt per token.
        let mut present = [0u64; 4];
        for &b in text.as_bytes() {
            present[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        let has_byte = |b: u8| (present[(b >> 6) as usize] & (1u64 << (b & 63))) != 0;
        let mut frags = vec![Err(text)];
        for &k in order {
            let t = &self.added[k];
            let tb = t.content.as_bytes();
            if tb.is_empty() || !has_byte(tb[0]) || !has_byte(tb[tb.len() - 1]) {
                continue;
            }
            if !frags
                .iter()
                .any(|f| matches!(f, Err(s) if s.contains(t.content.as_str())))
            {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Err(s) = f else {
                    next.push(f);
                    continue;
                };
                let mut start = 0;
                for (i, m) in s.match_indices(t.content.as_str()) {
                    if i > start {
                        next.push(Err(&s[start..i]));
                    }
                    next.push(Ok(t.id));
                    start = i + m.len();
                }
                if start < s.len() {
                    next.push(Err(&s[start..]));
                }
            }
            frags = next;
        }
        frags
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overflow() -> Error {
        Error::InvalidArgument("test prompt limit exceeded".into())
    }

    #[test]
    fn raw_id_budget_checks_prefix_bulk_added_id_and_suffix() -> Result<()> {
        let mut tok = Tokenizer::from_json(&crate::json::parse(
            r#"{"pre_tokenizer":{"type":"ByteLevel","use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1,"<mark>":2},"merges":[]},"added_tokens":[{"id":2,"content":"<mark>","special":true}]}"#,
        )?)?;
        tok.prefix = vec![3];
        tok.suffix = vec![4];
        let text = "ab<mark>";
        for max in [0, 2, 3, 4] {
            let result = tok.encode_with_limit(text, true, max, overflow);
            assert!(
                matches!(result, Err(Error::InvalidArgument(s)) if s == "test prompt limit exceeded")
            );
        }
        let bounded = tok.encode_with_limit(text, true, 5, overflow)?;
        assert_eq!(bounded, [3, 0, 1, 2, 4]);
        assert_eq!(bounded, tok.encode(text, true)?);
        assert_eq!(tok.encode_with_limit(text, false, 3, overflow)?, [0, 1, 2]);
        Ok(())
    }

    #[test]
    fn raw_id_budget_keeps_wordpiece_unknown_fallback() -> Result<()> {
        let tok = Tokenizer::from_json(&crate::json::parse(
            r###"{"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[UNK]":0,"a":1,"##a":2}}}"###,
        )?)?;
        assert_eq!(tok.encode_with_limit("aaax", false, 1, overflow)?, [0]);
        assert!(matches!(
            tok.encode_with_limit("aaa", false, 1, overflow),
            Err(Error::InvalidArgument(s)) if s == "test prompt limit exceeded"
        ));
        assert_eq!(tok.encode_with_limit("aaa", false, 3, overflow)?, [1, 2, 2]);
        Ok(())
    }
}
