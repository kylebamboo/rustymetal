//! Zero-dependency pure-Rust Jinja2 subset engine for GGUF & Hugging Face `tokenizer.chat_template`.
//!
//! Supports the full chat-template subset used across modern local LLMs (Qwen2/3/3.5/4, Gemma 4,
//! Inkling 2, Llama 3/4, Muse-Glimmer, DeepSeek-R1, Mistral, Phi-3/4), including:
//! - Hugging Face / GGUF reference whitespace controls (`keep_trailing_newline = false`,
//!   `lstrip_blocks = true`, `trim_blocks = true`, `{%-`/`-%}`, `{{-`/`-}}`, `{%+`);
//! - `{% if / elif / else %}`, `{% for %}` (tuple unpacking, loop filter `if`, `else`, `break`,
//!   `continue`, `loop.*`), `{% set x = ... %}`, `{% set ns.x = ... %}`, block-capture
//!   `{% set x %}...{% endset %}`, recursive/forward `{% macro %}`, and HF `{% generation %}`;
//! - 11-level Jinja2 operator precedence (`|` tighter than arithmetic, `not` looser than `is`/`in`,
//!   1-branch & 2-branch ternary, implicit adjacent string concatenation, Python `True`/`False`/`None`);
//! - Filters (`tojson`, `dictsort`, `sort(attribute=...)`, `default`, `trim`, `map`, `select`,
//!   `format`, ...), `is` tests, `str.*` / `dict.*` methods, `namespace()`, `range()`,
//!   `raise_exception()`, and UTC civil `strftime_now()`.

mod ast;
mod builtins;
mod eval;
mod expr_parser;
mod lexer;
mod methods;
mod parser;
pub mod presets;
mod value;

pub use value::{BuiltinFn, SharedNamespace, Value};

use crate::Result;
use crate::json::Json;
use std::collections::HashMap;

/// A compiled Jinja2 chat template AST ready for repeated rendering.
#[derive(Clone, Debug)]
pub struct ChatTemplate {
    stmts: Vec<ast::Stmt>,
    mentions_bracket_think: bool,
    fixed_now_unix_secs: Option<i64>,
}

impl ChatTemplate {
    /// Lex and parse a Jinja2 template string.
    pub fn parse(source: &str) -> Result<Self> {
        let pieces = lexer::lex_template(source)?;
        let stmts = parser::parse_pieces(&pieces)?;
        Ok(Self {
            stmts,
            mentions_bracket_think: source.contains("[THINK]"),
            fixed_now_unix_secs: None,
        })
    }

    /// Pin `strftime_now(...)` calls during rendering to a deterministic UTC Unix timestamp.
    pub fn with_fixed_now_unix_secs(mut self, unix_secs: i64) -> Self {
        self.fixed_now_unix_secs = Some(unix_secs);
        self
    }

    /// Whether the template source spells Mistral's `[THINK]` tag (a reasoning template).
    pub fn mentions_bracket_think(&self) -> bool {
        self.mentions_bracket_think
    }

    /// Render the compiled template against `context`.
    pub fn render(&self, context: HashMap<String, Value>) -> Result<String> {
        let mut ev = eval::Evaluator::new(context, &self.stmts, self.fixed_now_unix_secs);
        let mut out = String::new();
        ev.exec_block(&self.stmts, &mut out)?;
        Ok(out)
    }

    /// Render directly from a [`Json`] context object (`Json::Object`).
    pub fn render_json(&self, ctx_obj: &Json) -> Result<String> {
        let mut map = HashMap::new();
        if let Json::Object(entries) = ctx_obj {
            for (k, v) in entries {
                map.insert(k.clone(), Value::from_json(v));
            }
        }
        self.render(map)
    }
}

/// Convenience helper to parse and render `template_src` in one call.
pub fn render_template(template_src: &str, context: HashMap<String, Value>) -> Result<String> {
    ChatTemplate::parse(template_src)?.render(context)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_now_unix_secs_renders_deterministic_utc_date() {
        let tmpl = match ChatTemplate::parse("{{ strftime_now('%Y-%m-%d') }}|{{ strftime_now('%Y-%m-%dT%H:%M:%SZ') }}") {
            Ok(t) => t.with_fixed_now_unix_secs(1_767_225_600),
            Err(e) => panic!("parse failed: {e}"),
        };
        let rendered = match tmpl.render(HashMap::new()) {
            Ok(s) => s,
            Err(e) => panic!("render failed: {e}"),
        };
        assert_eq!(rendered, "2026-01-01|2026-01-01T00:00:00Z");
    }
}
