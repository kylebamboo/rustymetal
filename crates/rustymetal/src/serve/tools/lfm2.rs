//! LFM2 Pythonic tool calls: `<|tool_call_start|>[fn(a="x", b=1, c=True, d=None)]<|tool_call_end|>`.
//!
//! Includes the Pythonic call-list parser (single & parallel calls, single/double/triple-quoted
//! strings with escapes, ints/floats, `True`/`False`/`None`, lists/tuples, dicts), history call
//! rendering, assistant-turn inlining for LFM2 Jinja templates (which render `turn.content` only),
//! and strict/auto GBNF grammar generation.

use super::format::{LFM2_CALL_END, LFM2_CALL_START};
use super::grammar::{check_ident, gbnf_lit, property_names};
use super::regions::Call;
use super::{ToolDef, ToolFamily, history_call, serialize_json};
use crate::grammar::{Grammar, GrammarActivation, cached_compile_gbnf};
use crate::json::{self, Json};
use crate::serve::chat::json_quote;
use crate::Result;

const MAX_NESTING_DEPTH: usize = 64;

/// Parse the inner text between `<|tool_call_start|>` and `<|tool_call_end|>` as a non-empty
/// Pythonic list of function calls `[fn1(k="v"), fn2(n=1)]`. Returns `None` on any syntax error
/// so the caller falls back to emitting the raw region as plain content.
pub(super) fn parse_calls(block: &str) -> Option<Vec<Call>> {
    let mut p = PyParser::new(block);
    p.parse_call_list()
}

struct PyParser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> PyParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0, depth: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn consume_byte(&mut self, want: u8) -> bool {
        if self.peek() == Some(want) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_call_list(&mut self) -> Option<Vec<Call>> {
        self.skip_ws();
        if !self.consume_byte(b'[') {
            return None;
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            return None;
        }
        let mut calls = Vec::new();
        loop {
            calls.push(self.parse_call()?);
            self.skip_ws();
            if self.consume_byte(b',') {
                self.skip_ws();
                if self.consume_byte(b']') {
                    break;
                }
            } else if self.consume_byte(b']') {
                break;
            } else {
                return None;
            }
        }
        self.skip_ws();
        (self.pos == self.src.len() && !calls.is_empty()).then_some(calls)
    }

    fn parse_call(&mut self) -> Option<Call> {
        self.skip_ws();
        let name = self.parse_ident(true)?;
        self.skip_ws();
        if !self.consume_byte(b'(') {
            return None;
        }
        self.skip_ws();
        let mut entries = Vec::new();
        if self.consume_byte(b')') {
            return Some((name, "{}".to_string()));
        }
        loop {
            let key = self.parse_ident(false)?;
            self.skip_ws();
            if !self.consume_byte(b'=') || self.peek() == Some(b'=') {
                return None;
            }
            self.skip_ws();
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            if self.consume_byte(b',') {
                self.skip_ws();
                if self.consume_byte(b')') {
                    break;
                }
            } else if self.consume_byte(b')') {
                break;
            } else {
                return None;
            }
        }
        Some((name, serialize_json(&Json::Object(entries))))
    }

    fn parse_ident(&mut self, allow_dot: bool) -> Option<String> {
        let start = self.pos;
        let first = self.peek()?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        self.pos += 1;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || (allow_dot && b == b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Some(self.src[start..self.pos].to_string())
    }

    fn parse_value(&mut self) -> Option<Json> {
        if self.depth >= MAX_NESTING_DEPTH {
            return None;
        }
        self.depth += 1;
        let res = self.parse_value_inner();
        self.depth -= 1;
        res
    }

    fn parse_value_inner(&mut self) -> Option<Json> {
        self.skip_ws();
        match self.peek()? {
            b'"' | b'\'' => self.parse_string().map(Json::String),
            b'[' => self.parse_sequence(b'[', b']'),
            b'(' => self.parse_sequence(b'(', b')'),
            b'{' => self.parse_dict(),
            b'-' | b'+' | b'0'..=b'9' | b'.' => self.parse_number(),
            _ => {
                if self.consume_keyword("True") {
                    Some(Json::Bool(true))
                } else if self.consume_keyword("False") {
                    Some(Json::Bool(false))
                } else if self.consume_keyword("None") {
                    Some(Json::Null)
                } else {
                    None
                }
            }
        }
    }

    fn consume_keyword(&mut self, kw: &str) -> bool {
        if !self.rest().starts_with(kw) {
            return false;
        }
        let after = self.pos + kw.len();
        if self.src.as_bytes().get(after).is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_') {
            return false;
        }
        self.pos = after;
        true
    }

    fn parse_sequence(&mut self, open: u8, close: u8) -> Option<Json> {
        if !self.consume_byte(open) {
            return None;
        }
        self.skip_ws();
        let mut items = Vec::new();
        if self.consume_byte(close) {
            return Some(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.consume_byte(b',') {
                self.skip_ws();
                if self.consume_byte(close) {
                    break;
                }
            } else if self.consume_byte(close) {
                break;
            } else {
                return None;
            }
        }
        Some(Json::Array(items))
    }

    fn parse_dict(&mut self) -> Option<Json> {
        if !self.consume_byte(b'{') {
            return None;
        }
        self.skip_ws();
        let mut entries = Vec::new();
        if self.consume_byte(b'}') {
            return Some(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if !self.consume_byte(b':') {
                return None;
            }
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            if self.consume_byte(b',') {
                self.skip_ws();
                if self.consume_byte(b'}') {
                    break;
                }
            } else if self.consume_byte(b'}') {
                break;
            } else {
                return None;
            }
        }
        Some(Json::Object(entries))
    }

    fn parse_hex(&mut self, n: usize) -> Option<u32> {
        let s = self.rest().get(..n)?;
        if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.pos += n;
        u32::from_str_radix(s, 16).ok()
    }

    fn parse_string(&mut self) -> Option<String> {
        let q = self.peek()?;
        if q != b'"' && q != b'\'' {
            return None;
        }
        let triple = if q == b'"' { "\"\"\"" } else { "'''" };
        let is_triple = self.rest().starts_with(triple);
        self.pos += if is_triple { 3 } else { 1 };
        let mut out = String::new();
        while self.pos < self.src.len() {
            if is_triple {
                if self.rest().starts_with(triple) {
                    self.pos += 3;
                    return Some(out);
                }
            } else if self.peek() == Some(q) {
                self.pos += 1;
                return Some(out);
            }
            let b = self.peek()?;
            if b == b'\\' {
                self.pos += 1;
                let esc = self.rest().chars().next()?;
                self.pos += esc.len_utf8();
                match esc {
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'a' => out.push('\u{0007}'),
                    'v' => out.push('\u{000B}'),
                    '0' => out.push('\0'),
                    '/' => out.push('/'),
                    '\n' => {}
                    '\r' => {
                        self.consume_byte(b'\n');
                    }
                    'x' => {
                        let code = self.parse_hex(2)?;
                        out.push(char::from_u32(code)?);
                    }
                    'u' => {
                        let code = self.parse_hex(4)?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.rest().starts_with("\\u") {
                                return None;
                            }
                            self.pos += 2;
                            let low = self.parse_hex(4)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            out.push(char::from_u32(cp)?);
                        } else {
                            out.push(char::from_u32(code)?);
                        }
                    }
                    'U' => {
                        let code = self.parse_hex(8)?;
                        out.push(char::from_u32(code)?);
                    }
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                let ch = self.rest().chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<Json> {
        let start = self.pos;
        let has_plus = self.consume_byte(b'+');
        let has_minus = !has_plus && self.consume_byte(b'-');
        let digits_start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        let has_int = self.pos > digits_start;
        let mut has_dot = false;
        let mut has_frac = false;
        if self.consume_byte(b'.') {
            has_dot = true;
            let frac_start = self.pos;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            has_frac = self.pos > frac_start;
        }
        if !has_int && !has_frac {
            self.pos = start;
            return None;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return None;
            }
        }
        if self.peek().is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.') {
            return None;
        }
        let body_start = if has_plus || has_minus { start + 1 } else { start };
        let body = &self.src[body_start..self.pos];
        let mut norm = String::with_capacity(body.len() + 3);
        if has_minus {
            norm.push('-');
        }
        if !has_int && has_dot {
            norm.push('0');
        }
        norm.push_str(body);
        if has_dot && !has_frac {
            // Normalize Python `1.` / `1.e2` to RFC 8259 `1.0` / `1.0e2`.
            if let Some(dot) = norm.find('.') {
                norm.insert(dot + 1, '0');
            }
        }
        match json::parse(&norm).ok()? {
            n @ Json::Number(_) => Some(n),
            _ => None,
        }
    }
}

/// Render a JSON value in Python literal syntax (`True`, `False`, `None`, double-quoted strings).
pub(super) fn py_value(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("None"),
        Json::Bool(true) => out.push_str("True"),
        Json::Bool(false) => out.push_str("False"),
        Json::Number(n) => out.push_str(n.as_str()),
        Json::String(s) => out.push_str(&json_quote(s)),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_value(item, out);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            out.push('{');
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json_quote(k));
                out.push_str(": ");
                py_value(val, out);
            }
            out.push('}');
        }
    }
}

/// Render one assistant turn's tool calls as `<|tool_call_start|>[fn(k="v"), ...]<|tool_call_end|>`.
pub(super) fn render_calls(calls: &[(String, String)]) -> String {
    let mut out = String::from(LFM2_CALL_START);
    out.push('[');
    for (i, (name, args_json)) in calls.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
        out.push('(');
        if let Ok(Json::Object(kvs)) = json::parse(args_json) {
            for (j, (k, v)) in kvs.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                out.push_str(k);
                out.push('=');
                py_value(v, &mut out);
            }
        }
        out.push(')');
    }
    out.push(']');
    out.push_str(LFM2_CALL_END);
    out
}

/// LFM2's chat template renders `turn.content` only (never `turn.tool_calls`). For `ToolFamily::Lfm2`,
/// fold any assistant message's `tool_calls` array into its `content` as Pythonic calls and drop
/// `"tool_calls"` so the template renders a faithful multi-turn prompt.
pub(crate) fn maybe_inline_calls(family: ToolFamily, msgs: Vec<Json>) -> Vec<Json> {
    if family != ToolFamily::Lfm2 {
        return msgs;
    }
    msgs.into_iter()
        .map(|m| {
            let Json::Object(mut fields) = m else { return m };
            let is_asst = fields.iter().any(|(k, v)| k == "role" && v.as_str() == Some("assistant"));
            if !is_asst {
                return Json::Object(fields);
            }
            let calls: Vec<(String, String)> = fields
                .iter()
                .find(|(k, _)| k == "tool_calls")
                .and_then(|(_, v)| v.as_array())
                .map(|arr| arr.iter().map(history_call).collect())
                .unwrap_or_default();
            if calls.is_empty() {
                return Json::Object(fields);
            }
            let rendered = render_calls(&calls);
            fields.retain(|(k, _)| k != "tool_calls");
            if let Some((_, content)) = fields.iter_mut().find(|(k, _)| k == "content") {
                let mut text = match &*content {
                    Json::String(s) => s.clone(),
                    Json::Null => String::new(),
                    other => serialize_json(other),
                };
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&rendered);
                *content = Json::String(text);
            } else {
                fields.push(("content".into(), Json::String(rendered)));
            }
            Json::Object(fields)
        })
        .collect()
}

/// Shared LFM2 Pythonic value rules (single- and double-quoted strings, ints/floats, `True`/`False`/`None`).
const PY_VALUE_RULES: &str = r#"py-sp ::= [ \t]*
py-dqstr ::= "\"" ([^"\\\r\n] | "\\" (["\\/bfnrt'a0v] | "x" [0-9a-fA-F] [0-9a-fA-F] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
py-sqstr ::= "'" ([^'\\\r\n] | "\\" (['\\/bfnrt"a0v] | "x" [0-9a-fA-F] [0-9a-fA-F] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "'"
py-str ::= py-dqstr | py-sqstr
py-int ::= "-"? ("0" | [1-9] [0-9]*)
py-num ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
py-bool ::= "True" | "False"
py-none ::= "None"
py-key ::= [A-Za-z_] [A-Za-z0-9_-]*
py-arr ::= "[" py-sp (py-val (py-sp "," py-sp py-val)*)? py-sp "]"
py-obj ::= "{" py-sp (py-str py-sp ":" py-sp py-val (py-sp "," py-sp py-str py-sp ":" py-sp py-val)*)? py-sp "}"
py-val ::= py-str | py-num | py-bool | py-none | py-arr | py-obj
"#;

fn py_type_rule(ty: &str) -> &'static str {
    match ty {
        "string" => "py-str",
        "integer" => "py-int",
        "number" => "py-num",
        "boolean" => "py-bool",
        "null" => "py-none",
        "array" => "py-arr",
        "object" => "py-obj",
        _ => "py-val",
    }
}

fn py_single_quoted_lit(s: &str) -> String {
    let mut inner = String::from("'");
    for c in s.chars() {
        match c {
            '\'' => inner.push_str("\\'"),
            '\\' => inner.push_str("\\\\"),
            '\n' => inner.push_str("\\n"),
            '\r' => inner.push_str("\\r"),
            '\t' => inner.push_str("\\t"),
            c => inner.push(c),
        }
    }
    inner.push('\'');
    gbnf_lit(&inner)
}

fn py_prop_rule(schema: Option<&Json>) -> String {
    if let Some(Json::Array(vals)) = schema.and_then(|s| s.get("enum")) {
        let mut alts = Vec::new();
        for v in vals {
            match v {
                Json::String(s) => {
                    alts.push(gbnf_lit(&json_quote(s)));
                    alts.push(py_single_quoted_lit(s));
                }
                other => {
                    let mut rendered = String::new();
                    py_value(other, &mut rendered);
                    alts.push(gbnf_lit(&rendered));
                }
            }
        }
        if !alts.is_empty() {
            return format!("({})", alts.join(" | "));
        }
    }
    match schema.and_then(|s| s.get("type")) {
        Some(Json::String(t)) => py_type_rule(t).to_string(),
        Some(Json::Array(ts)) => {
            let mut rules: Vec<&str> = ts.iter().filter_map(Json::as_str).map(py_type_rule).collect();
            rules.dedup();
            if rules.is_empty() {
                "py-val".to_string()
            } else if rules.len() == 1 {
                rules[0].to_string()
            } else {
                format!("({})", rules.join(" | "))
            }
        }
        _ => "py-val".to_string(),
    }
}

/// Compile the LFM2 Pythonic tool-call grammar (`forced`: starts at `<|tool_call_start|>`,
/// lazy: continues immediately after `<|tool_call_start|>`).
pub(super) fn grammar(active: &[&ToolDef], forced: bool, parallel: bool) -> Result<(Grammar, GrammarActivation)> {
    let mut rules = String::new();
    let mut alts = Vec::new();
    for (ti, t) in active.iter().enumerate() {
        let props = t.parameters.get("properties");
        let names = property_names(t);
        let has_required = t
            .parameters
            .get("required")
            .and_then(Json::as_array)
            .is_some_and(|r| !r.is_empty());
        let kv = if names.is_empty() {
            "py-key py-sp \"=\" py-sp py-val".to_string()
        } else {
            let mut kv_alts = Vec::new();
            for k in names {
                check_ident("LFM2", k)?;
                kv_alts.push(format!("\"{k}\" py-sp \"=\" py-sp {}", py_prop_rule(props.and_then(|p| p.get(k)))));
            }
            format!("({})", kv_alts.join(" | "))
        };
        let args_body = if has_required {
            format!("pykv-{ti} (py-sp \",\" py-sp pykv-{ti})*")
        } else {
            format!("(pykv-{ti} (py-sp \",\" py-sp pykv-{ti})*)?")
        };
        rules.push_str(&format!(
            "pykv-{ti} ::= {kv}\npyfn-{ti} ::= \"{}(\" py-sp {args_body} py-sp \")\"\n",
            t.name
        ));
        alts.push(format!("pyfn-{ti}"));
    }
    let fns = alts.join(" | ");
    let calls = if parallel { "fns (py-sp \",\" py-sp fns)*" } else { "fns" };
    let body = format!("\"[\" py-sp {calls} py-sp \"]\" \"{LFM2_CALL_END}\"");
    let (root, act) = if forced {
        (format!("\"{LFM2_CALL_START}\" {body}"), GrammarActivation::OnAnswerStart)
    } else {
        (body, GrammarActivation::AfterAnswerTrigger(LFM2_CALL_START.into()))
    };
    let src = format!("root ::= {root}\nfns ::= {fns}\n{rules}{PY_VALUE_RULES}");
    Ok((cached_compile_gbnf(&src)?, act))
}
