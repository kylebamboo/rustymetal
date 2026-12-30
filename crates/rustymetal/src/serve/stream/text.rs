//! Text-level stream helpers: user stop-string holdback ([`StopMatcher`]) and the incremental
//! `<think>...</think>` splitter ([`ThinkSplitter`]).

use super::{decode_answer_tokens, in_band_special_tags};
use crate::{Result, tokenizer::Tokenizer};

pub(super) struct IncrementalTokenText {
    in_band_tags: bool,
    count: usize,
    wp_ids: Vec<u32>,
    tail_bytes: Vec<u8>,
    lstrip: Option<bool>,
    special_map: Option<Vec<(u32, &'static str)>>,
    text: String,
}

impl IncrementalTokenText {
    pub(super) fn new(in_band_tags: bool) -> Self {
        Self {
            in_band_tags,
            count: 0,
            wp_ids: Vec::new(),
            tail_bytes: Vec::with_capacity(8),
            lstrip: None,
            special_map: None,
            text: String::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The text without trailing U+FFFD. Deliberate, also at finish: a trailing U+FFFD comes from
    /// bytes cut off by the token limit (or invalid ones) and carries no text, so streamed and
    /// non-streamed output (both built from this) drop it, while `Tokenizer::decode` keeps it.
    #[inline]
    pub(super) fn clean(&self) -> &str {
        self.text.trim_end_matches('\u{fffd}')
    }

    pub(super) fn push(&mut self, tok: &Tokenizer, id: u32) -> Result<()> {
        self.count += 1;
        if tok.is_wordpiece() {
            self.wp_ids.push(id);
            self.text = if self.in_band_tags {
                decode_answer_tokens(tok, &self.wp_ids)?
            } else {
                tok.decode(&self.wp_ids, true)?
            };
            return Ok(());
        }
        if self.in_band_tags {
            let map = self.special_map.get_or_insert_with(|| {
                in_band_special_tags()
                    .filter_map(|tag| tok.token_to_id(tag).map(|tid| (tid, tag)))
                    .collect()
            });
            if let Some(&(_, tag)) = map.iter().find(|&&(sid, _)| sid == id) {
                if !self.tail_bytes.is_empty() {
                    self.text.push_str(&String::from_utf8_lossy(&self.tail_bytes));
                    self.tail_bytes.clear();
                }
                self.text.push_str(tag);
                self.lstrip = Some(tok.lstrip_leading_space());
                return Ok(());
            }
        }
        let lstrip = self.lstrip.get_or_insert_with(|| tok.lstrip_leading_space());
        let prev_tail = self.tail_bytes.len();
        tok.append_token_bytes(id, true, lstrip, &mut self.tail_bytes)?;
        if self.tail_bytes.len() > prev_tail {
            self.drain_valid_utf8();
        }
        Ok(())
    }

    /// Append `s` as if it had been decoded from tokens (a synthetic marker for the tool parser).
    pub(super) fn push_text(&mut self, s: &str) {
        self.count += 1;
        if !self.tail_bytes.is_empty() {
            self.text.push_str(&String::from_utf8_lossy(&self.tail_bytes));
            self.tail_bytes.clear();
        }
        self.text.push_str(s);
    }

    fn drain_valid_utf8(&mut self) {
        let mut pos = 0usize;
        while pos < self.tail_bytes.len() {
            match std::str::from_utf8(&self.tail_bytes[pos..]) {
                Ok(valid) => {
                    self.text.push_str(valid);
                    self.tail_bytes.clear();
                    return;
                }
                Err(err) => {
                    let v = err.valid_up_to();
                    if v > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.tail_bytes[pos..pos + v]) {
                            self.text.push_str(valid);
                        }
                        pos += v;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.text.push('\u{fffd}');
                            pos += bad_len;
                        }
                        None => break,
                    }
                }
            }
        }
        if pos > 0 {
            self.tail_bytes.drain(..pos);
        }
    }
}

fn longest_suffix_prefix(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.is_char_boundary(haystack.len() - k)
            && needle.is_char_boundary(k)
            && haystack[haystack.len() - k..] == needle[..k]
        {
            return k;
        }
    }
    0
}

/// Holds back partial user stop-string suffixes and triggers exact stop truncation when matched.
pub struct StopMatcher {
    stops: Vec<String>,
    emitted: usize,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        StopMatcher { stops, emitted: 0 }
    }

    /// Inspect monotonically growing `decoded` UTF-8 text and return `(safe_delta, hit_stop)`.
    pub fn step(&mut self, decoded: &str) -> (String, bool) {
        if decoded.len() <= self.emitted {
            return (String::new(), false);
        }
        let Some(unemitted) = decoded.get(self.emitted..) else {
            self.emitted = decoded.len();
            return (String::new(), false);
        };
        if self.stops.is_empty() {
            self.emitted = decoded.len();
            return (unemitted.to_string(), false);
        }
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = unemitted.find(st.as_str()) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            let delta = unemitted.get(..pos).unwrap_or("").to_string();
            self.emitted = decoded.len();
            return (delta, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|st| longest_suffix_prefix(unemitted, st))
            .max()
            .unwrap_or(0);
        let safe_end = unemitted.len() - hold;
        let delta = unemitted.get(..safe_end).unwrap_or("").to_string();
        self.emitted += safe_end;
        (delta, false)
    }

    /// Flush any held-back partial suffix at natural EOS / length termination.
    pub fn finish(&mut self, decoded: &str) -> String {
        if decoded.len() <= self.emitted {
            return String::new();
        }
        let rest = decoded.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = decoded.len();
        rest
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ThinkPhase {
    DetectOpen,
    StripPostOpenNewline,
    InThink,
    StripPostCloseNewline { after_tool: bool },
    InContent,
}

/// Incremental `<think>...</think>` (or, with [`ThinkSplitter::with_tags`], `[THINK]...[/THINK]`) splitter emitting `(reasoning_delta, content_delta)`.
pub struct ThinkSplitter {
    enabled: bool,
    /// The tags that open and close a thought (`<think>` / `</think>`, or `[THINK]` / `[/THINK]`).
    open: &'static str,
    close: &'static str,
    phase: ThinkPhase,
    buf: String,
    /// A tag that also ends the thought (kept at the start of the content), e.g. `<tool_call>`
    /// for models that open a call without closing `</think>`.
    early_close: Option<&'static str>,
    /// `early_close` occurrences that may end the thought: only those its special token produced.
    early_tokens: usize,
    interleaved: bool,
    /// The thought ended early: a `</think>` the model still writes right after a call
    /// (`</tool_call>`, then only whitespace) is dropped.
    drop_late_close: bool,
    /// The last few bytes of emitted content (to see whether it ends at a call's close).
    recent: String,
}

const CALL_CLOSE: &str = "</tool_call>";

impl ThinkSplitter {
    pub(super) fn clear_pending_text(&mut self) {
        self.buf.clear();
    }

    pub fn new(enabled: bool, prefilled_think_open: bool) -> Self {
        let phase = if !enabled {
            ThinkPhase::InContent
        } else if prefilled_think_open {
            ThinkPhase::InThink
        } else {
            ThinkPhase::DetectOpen
        };
        ThinkSplitter { enabled, open: "<think>", close: "</think>", phase, buf: String::new(), early_close: None, early_tokens: 0, interleaved: false, drop_late_close: false, recent: String::new() }
    }

    /// Split on `open` / `close` instead of `<think>` / `</think>`.
    pub fn with_tags(mut self, open: &'static str, close: &'static str) -> Self {
        self.open = open;
        self.close = close;
        self
    }

    /// Also end the thought at `tag`, which stays in the content.
    pub fn set_early_close(&mut self, tag: &'static str) {
        self.early_close = Some(tag);
    }

    pub(super) fn allow_interleaved(&mut self) {
        self.interleaved = true;
    }

    pub(super) fn tool_call_boundary(&mut self) {
        if self.enabled && self.interleaved && self.buf.trim().is_empty() {
            self.phase = match self.phase {
                ThinkPhase::InContent => ThinkPhase::DetectOpen,
                ThinkPhase::StripPostCloseNewline { .. } => ThinkPhase::StripPostCloseNewline { after_tool: true },
                phase => phase,
            };
        }
    }

    /// The next `early_close` tag in the thought came from its special token (or the vocabulary
    /// has none), so it ends the thought; a tag spelled in ordinary text does not.
    pub fn allow_early_close(&mut self) {
        if self.phase != ThinkPhase::InContent {
            self.early_tokens = self.early_tokens.saturating_add(1);
        }
    }

    pub fn push(&mut self, text: &str) -> (String, String) {
        if !self.enabled || text.is_empty() {
            return (String::new(), text.to_string());
        }
        self.buf.push_str(text);
        let mut reasoning = String::new();
        let mut content = String::new();
        loop {
            match self.phase {
                ThinkPhase::DetectOpen => {
                    let trimmed = self.buf.trim_start_matches([' ', '\n', '\r', '\t']);
                    if trimmed.is_empty() && (!self.interleaved || self.buf.len() <= 32) {
                        break;
                    }
                    if self.drop_late_close && trimmed.starts_with(self.close) {
                        self.buf = trimmed[self.close.len()..].to_string();
                        self.drop_late_close = false;
                        self.phase = ThinkPhase::StripPostCloseNewline { after_tool: true };
                        continue;
                    }
                    let open = self.open;
                    if let Some(after) = trimmed.strip_prefix(open) {
                        self.drop_late_close = false;
                        self.buf = after.to_string();
                        self.phase = ThinkPhase::StripPostOpenNewline;
                    } else if !trimmed.is_empty() && (open.starts_with(trimmed) || (self.drop_late_close && self.close.starts_with(trimmed))) {
                        break;
                    } else {
                        content.push_str(&self.buf);
                        self.buf.clear();
                        self.phase = ThinkPhase::InContent;
                        break;
                    }
                }
                ThinkPhase::StripPostOpenNewline => {
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(rest) = self.buf.strip_prefix('\n') {
                        self.buf = rest.to_string();
                    }
                    self.phase = ThinkPhase::InThink;
                }
                ThinkPhase::InThink => {
                    let close_tag = self.close;
                    let early = self.early_close.filter(|_| self.early_tokens > 0).and_then(|t| self.buf.find(t));
                    let close = self.buf.find(close_tag);
                    if let Some(pos) = early.filter(|&e| close.is_none_or(|c| e < c)) {
                        reasoning.push_str(self.buf.get(..pos).unwrap_or("").trim_end());
                        self.buf.drain(..pos);
                        self.early_tokens = 0;
                        // Only `<think>` models write a late `</think>` after a call; a `[` in
                        // a Mistral call's arguments must not be held back for `[/THINK]`.
                        self.drop_late_close = self.open == "<think>";
                        self.phase = ThinkPhase::InContent;
                    } else if let Some(pos) = close {
                        // the whitespace before the close tag is not reasoning (held back below)
                        reasoning.push_str(self.buf.get(..pos).unwrap_or("").trim_end());
                        self.buf = self.buf.get(pos + close_tag.len()..).unwrap_or("").to_string();
                        self.early_tokens = 0;
                        self.phase = ThinkPhase::StripPostCloseNewline { after_tool: false };
                    } else {
                        let early_hold = self.early_close.map_or(0, |t| longest_suffix_prefix(&self.buf, t));
                        // trailing whitespace may be the one before the close tag: hold it back
                        let tag_hold = longest_suffix_prefix(&self.buf, close_tag).max(early_hold);
                        let head = self.buf.get(..self.buf.len() - tag_hold).unwrap_or("");
                        let hold = tag_hold + (head.len() - head.trim_end().len());
                        let safe = self.buf.len() - hold;
                        if safe > 0 {
                            reasoning.push_str(self.buf.get(..safe).unwrap_or(""));
                            self.buf.drain(..safe);
                        }
                        break;
                    }
                }
                ThinkPhase::StripPostCloseNewline { after_tool } => {
                    if self.buf.is_empty() {
                        break;
                    }
                    let rest = self.buf.trim_start_matches('\n');
                    if rest.is_empty() && self.buf.len() <= 2 {
                        break;
                    }
                    self.buf = rest.to_string();
                    self.phase = if after_tool { ThinkPhase::DetectOpen } else { ThinkPhase::InContent };
                }
                ThinkPhase::InContent if self.drop_late_close => {
                    let close_tag = self.close;
                    if let Some(pos) = self.buf.find(close_tag) {
                        let before: String = self.buf.drain(..pos).collect();
                        let after_call = format!("{}{before}", self.recent).trim_end().ends_with(CALL_CLOSE);
                        self.note_emitted(&before);
                        content.push_str(&before);
                        self.buf.drain(..close_tag.len());
                        if after_call {
                            self.drop_late_close = false;
                            self.phase = ThinkPhase::StripPostCloseNewline { after_tool: false };
                        } else {
                            // Inside a call's arguments or the answer: the tag is text.
                            self.note_emitted(close_tag);
                            content.push_str(close_tag);
                        }
                    } else {
                        let safe = self.buf.len() - longest_suffix_prefix(&self.buf, close_tag);
                        let text: String = self.buf.drain(..safe).collect();
                        self.note_emitted(&text);
                        content.push_str(&text);
                        break;
                    }
                }
                ThinkPhase::InContent => {
                    content.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
            }
        }
        (reasoning, content)
    }

    /// Keep the tail of emitted content long enough to hold `</tool_call>` plus whitespace.
    fn note_emitted(&mut self, text: &str) {
        self.recent.push_str(text);
        let keep = 64;
        if self.recent.len() > keep {
            let mut cut = self.recent.len() - keep;
            while !self.recent.is_char_boundary(cut) {
                cut += 1;
            }
            self.recent.drain(..cut);
        }
    }

    pub fn finish(&mut self) -> (String, String) {
        if self.buf.is_empty() {
            return (String::new(), String::new());
        }
        let rest = std::mem::take(&mut self.buf);
        match self.phase {
            ThinkPhase::InThink => (rest, String::new()),
            ThinkPhase::StripPostOpenNewline | ThinkPhase::StripPostCloseNewline { .. } => (String::new(), String::new()),
            ThinkPhase::DetectOpen | ThinkPhase::InContent => (String::new(), rest),
        }
    }

    pub fn is_in_content(&self) -> bool {
        !self.enabled || self.phase == ThinkPhase::InContent
    }

    pub fn is_in_thought(&self) -> bool {
        self.enabled && matches!(self.phase, ThinkPhase::StripPostOpenNewline | ThinkPhase::InThink)
    }

    pub fn is_awaiting_open(&self) -> bool {
        self.enabled && self.phase == ThinkPhase::DetectOpen && self.buf.is_empty()
    }

    pub fn has_buffered_detect_bytes(&self) -> bool {
        self.enabled && self.phase == ThinkPhase::DetectOpen && !self.buf.is_empty()
    }

    pub fn is_stripping_post_close_newline(&self) -> bool {
        self.enabled && matches!(self.phase, ThinkPhase::StripPostCloseNewline { .. })
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_split_call_marker_and_structural_thought_reentry() {
        let mut splitter = ThinkSplitter::new(true, true);
        splitter.set_early_close("<tool_call>");
        splitter.allow_interleaved();
        splitter.allow_early_close();
        assert_eq!(splitter.push("plan<tool_"), ("plan".into(), String::new()));
        assert_eq!(splitter.push("call>run<arg_key>key</arg_key></tool_call>"), (
            String::new(), "<tool_call>run<arg_key>key</arg_key></tool_call>".into(),
        ));
        splitter.tool_call_boundary();
        assert_eq!(splitter.push("</think>\n"), (String::new(), String::new()));
        assert_eq!(splitter.push("<thi"), (String::new(), String::new()));
        assert_eq!(splitter.push("nk>again</think>Visible"), ("again".into(), "Visible".into()));
        let quoted = " example: `<think>` literal";
        assert_eq!(splitter.push(quoted), (String::new(), quoted.into()));
    }

    #[test]
    fn block_start_whitespace_is_bounded() {
        let mut splitter = ThinkSplitter::new(true, false);
        splitter.allow_interleaved();
        assert_eq!(splitter.push(&" ".repeat(32)), (String::new(), String::new()));
        assert_eq!(splitter.push(" "), (String::new(), " ".repeat(33)));
        assert_eq!(splitter.push("<think>literal"), (String::new(), "<think>literal".into()));
    }

    #[test]
    fn is_in_thought_tracks_xml_bracket_prefilled_and_disabled_phases() {
        // Disabled splitter is never in thought.
        let mut off = ThinkSplitter::new(false, true);
        assert!(!off.is_in_thought());
        off.push("<think>body");
        assert!(!off.is_in_thought());

        // Prefilled open starts directly inside thought and exits on </think>.
        let mut pre = ThinkSplitter::new(true, true);
        assert!(pre.is_in_thought());
        pre.push("reasoning");
        assert!(pre.is_in_thought());
        pre.push("</think>");
        assert!(!pre.is_in_thought());
        pre.push("\n\nanswer");
        assert!(!pre.is_in_thought());

        // Non-prefilled DetectOpen -> StripPostOpenNewline -> InThink -> StripPostCloseNewline -> InContent.
        let mut s = ThinkSplitter::new(true, false);
        assert!(!s.is_in_thought());
        s.push("<think>");
        assert!(s.is_in_thought(), "StripPostOpenNewline counts as inside thought");
        s.push("\nstep 1");
        assert!(s.is_in_thought());
        s.push("</think>\n");
        assert!(!s.is_in_thought(), "StripPostCloseNewline is outside thought");
        s.push("done");
        assert!(!s.is_in_thought());

        // BracketThink tags.
        let mut br = ThinkSplitter::new(true, false).with_tags("[THINK]", "[/THINK]");
        assert!(!br.is_in_thought());
        br.push("[THINK]");
        assert!(br.is_in_thought());
        br.push("plan[/THINK]ans");
        assert!(!br.is_in_thought());
    }
}
