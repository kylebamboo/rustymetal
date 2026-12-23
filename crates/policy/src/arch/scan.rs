//! Byte-safe Rust & Cargo.toml source scanner for the architecture layer gate (`policy::arch`).
//!
//! Zero external crates, zero `unwrap`/`expect`, and 100% byte-indexed (`&[u8]`) so non-ASCII
//! UTF-8 bytes in comments, strings, or identifiers can never trigger char-boundary panics.

use std::fs;
use std::path::{Path, PathBuf};

/// One token produced by [`tokenize`], carrying its 1-based source line number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokKind,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokKind {
    Ident(String),
    ColonColon,
    LBrace,
    RBrace,
    LParen,
    RParen,
    Semi,
    Comma,
    Star,
    Other,
}

/// One extracted Rust path (`a::b::c`), from either a `use` tree or an inline qualified path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedPath {
    pub line: usize,
    pub segments: Vec<String>,
    pub from_use: bool,
    pub is_pub: bool,
    pub top_level: bool,
}

/// Extracted production items from a single Rust source file.
#[derive(Clone, Debug, Default)]
pub struct FileScan {
    pub declared_mods: Vec<String>,
    pub paths: Vec<ExtractedPath>,
}

/// True for test, example, and build-script files excluded from production dependency graphs.
pub fn is_non_prod_file(rel_path: &str) -> bool {
    let norm = rel_path.replace('\\', "/");
    if norm.contains("/tests/") || norm.contains("/examples/") || norm.starts_with("tests/") || norm.starts_with("examples/") {
        return true;
    }
    let name = norm.rsplit('/').next().unwrap_or(norm.as_str());
    name == "tests.rs"
        || name == "region_tests.rs"
        || name == "build.rs"
        || name.ends_with("_tests.rs")
        || (name.starts_with("tests_") && name.ends_with(".rs"))
}

/// Recursively collect `.rs` files under `dir` in deterministic sorted order.
pub fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let p = entry.map_err(|e| format!("dir entry in {}: {e}", dir.display()))?.path();
        if p.is_dir() {
            if !p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                collect_rs_files(&p, out)?;
            }
        } else if p.extension().is_some_and(|ext| ext == "rs") {
            out.push(p);
        }
    }
    out.sort();
    Ok(())
}

/// Parse production `[dependencies]` path dependencies from a crate `Cargo.toml`.
/// Ignores `[dev-dependencies]` and `[build-dependencies]`.
pub fn parse_cargo_prod_path_deps(toml_text: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_prod_deps = false;
    for raw in toml_text.lines() {
        let line = strip_toml_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim();
            let is_deps = sec == "dependencies"
                || sec.starts_with("dependencies.")
                || sec.ends_with(".dependencies")
                || sec.contains(".dependencies.");
            in_prod_deps = is_deps && !sec.contains("dev-dependencies") && !sec.contains("build-dependencies");
            continue;
        }
        if !in_prod_deps {
            continue;
        }
        if let Some(crate_dir) = extract_toml_path_value(line).and_then(|v| v.trim_end_matches('/').rsplit('/').next())
            && !crate_dir.is_empty()
            && !deps.iter().any(|d| d == crate_dir)
        {
            deps.push(crate_dir.to_string());
        }
    }
    deps.sort();
    deps
}

fn strip_toml_comment(line: &str) -> &str {
    let b = line.as_bytes();
    let (mut in_dq, mut in_sq, mut i) = (false, false, 0);
    while i < b.len() {
        match b[i] {
            b'\\' if in_dq && i + 1 < b.len() => i += 2,
            b'"' if !in_sq => { in_dq = !in_dq; i += 1; }
            b'\'' if !in_dq => { in_sq = !in_sq; i += 1; }
            b'#' if !in_dq && !in_sq => return &line[..i],
            _ => i += 1,
        }
    }
    line
}

fn extract_toml_path_value(line: &str) -> Option<&str> {
    let b = line.as_bytes();
    for i in 0..b.len().saturating_sub(3) {
        if (i == 0 || !is_ident_byte(b[i - 1])) && b[i..].starts_with(b"path") {
            let mut j = i + 4;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            if b.get(j) != Some(&b'=') { continue; }
            j += 1;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            let Some(&quote) = b.get(j).filter(|&&q| q == b'"' || q == b'\'') else { continue };
            let start = j + 1;
            let mut end = start;
            while end < b.len() && b[end] != quote { end += 1; }
            if end < b.len() {
                return Some(&line[start..end]);
            }
        }
    }
    None
}

/// Strip comments, strings, raw strings, and char/byte literals to ASCII spaces while preserving
/// every `\n` byte. 100% byte-indexed (UTF-8 safe).
pub fn strip_to_code_only(text: &str) -> Vec<u8> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' { out.push(b' '); i += 1; }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            out.extend_from_slice(b"  ");
            i += 2;
            let mut depth = 1usize;
            while i < b.len() && depth > 0 {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1; out.extend_from_slice(b"  "); i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1; out.extend_from_slice(b"  "); i += 2;
                } else {
                    out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
            continue;
        }
        if let Some(after) = try_consume_raw_string(b, i, &mut out) {
            i = after;
            continue;
        }
        let prefixed = (c == b'b' || c == b'c') && b.get(i + 1) == Some(&b'"') && (i == 0 || !is_ident_byte(b[i - 1]));
        if c == b'"' || prefixed {
            if prefixed { out.push(b' '); i += 1; }
            out.push(b' ');
            i += 1;
            while i < b.len() {
                let sc = b[i];
                out.push(if sc == b'\n' { b'\n' } else { b' ' });
                i += 1;
                if sc == b'\\' && i < b.len() {
                    out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                } else if sc == b'"' {
                    break;
                }
            }
            continue;
        }
        if let Some(after) = try_consume_char_lit(b, i, &mut out) {
            i = after;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn try_consume_raw_string(b: &[u8], i: usize, out: &mut Vec<u8>) -> Option<usize> {
    if i > 0 && is_ident_byte(b[i - 1]) {
        return None;
    }
    let r_pos = if b[i] == b'r' {
        i
    } else if (b[i] == b'b' || b[i] == b'c') && b.get(i + 1) == Some(&b'r') {
        i + 1
    } else {
        return None;
    };
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < b.len() && b[j] == b'#' { hashes += 1; j += 1; }
    if b.get(j) != Some(&b'"') {
        return None;
    }
    out.resize(out.len() + (j + 1 - i), b' ');
    let mut k = j + 1;
    while k < b.len() {
        let ch = b[k];
        out.push(if ch == b'\n' { b'\n' } else { b' ' });
        if ch == b'"' && k + hashes < b.len() && b[k + 1..=k + hashes].iter().all(|&h| h == b'#') {
            out.resize(out.len() + hashes, b' ');
            return Some(k + hashes + 1);
        }
        k += 1;
    }
    Some(k)
}

fn try_consume_char_lit(b: &[u8], i: usize, out: &mut Vec<u8>) -> Option<usize> {
    let q_pos = if b[i] == b'\'' {
        i
    } else if b[i] == b'b' && b.get(i + 1) == Some(&b'\'') && (i == 0 || !is_ident_byte(b[i - 1])) {
        i + 1
    } else {
        return None;
    };
    let next = *b.get(q_pos + 1)?;
    if next == b'\n' || next == b'\'' {
        return None;
    }
    let end = if next == b'\\' {
        let mut j = (q_pos + 3).min(b.len());
        while j < b.len() && b[j] != b'\'' && b[j] != b'\n' { j += 1; }
        if b.get(j) == Some(&b'\'') { j + 1 } else { return None }
    } else {
        let width = match next {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => 1,
        };
        let close = q_pos + 1 + width;
        if b.get(close) == Some(&b'\'') { close + 1 } else { return None }
    };
    push_masked(out, &b[i..end]);
    Some(end)
}

/// Strip items annotated with `#[cfg(test)]` or `#[cfg(all(test, ...))]` from comment/string-free
/// code bytes, preserving `#[cfg(not(test))]`, `#[cfg(any(test, ...))]`, and every `\n`.
pub fn strip_cfg_test_items(code: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(code.len());
    let mut i = 0;
    while i < code.len() {
        if code[i] == b'#'
            && let Some((attr_end, s, e)) = parse_outer_attr(code, i)
            && is_cfg_test_attr(&code[s..e])
        {
            push_masked(&mut out, &code[i..attr_end]);
            let item_end = skip_annotated_item(code, attr_end);
            push_masked(&mut out, &code[attr_end..item_end]);
            i = item_end;
            continue;
        }
        out.push(code[i]);
        i += 1;
    }
    out
}

fn push_masked(out: &mut Vec<u8>, slice: &[u8]) {
    for &byte in slice {
        out.push(if byte == b'\n' { b'\n' } else { b' ' });
    }
}

fn parse_outer_attr(code: &[u8], start: usize) -> Option<(usize, usize, usize)> {
    let mut j = start + 1;
    while j < code.len() && code[j].is_ascii_whitespace() { j += 1; }
    if code.get(j) != Some(&b'[') {
        return None;
    }
    let inner_start = j + 1;
    let mut depth = 1usize;
    j += 1;
    while j < code.len() && depth > 0 {
        if code[j] == b'[' { depth += 1; } else if code[j] == b']' { depth -= 1; }
        j += 1;
    }
    if depth == 0 { Some((j, inner_start, j - 1)) } else { None }
}

/// True if attribute inner bytes (between `[` and `]`) are `cfg(test)` or `cfg(all(test, ...))`.
pub fn is_cfg_test_attr(inner: &[u8]) -> bool {
    strip_ident_call(trim_ascii(inner), b"cfg").is_some_and(cfg_pred_implies_test)
}

fn cfg_pred_implies_test(pred: &[u8]) -> bool {
    let p = trim_ascii(pred);
    if p == b"test" {
        return true;
    }
    if strip_ident_call(p, b"not").is_some() {
        return false;
    }
    if let Some(args) = strip_ident_call(p, b"all") {
        return split_top_level_commas(args).into_iter().any(cfg_pred_implies_test);
    }
    if let Some(args) = strip_ident_call(p, b"any") {
        let parts = split_top_level_commas(args);
        return !parts.is_empty() && parts.into_iter().all(cfg_pred_implies_test);
    }
    false
}

fn strip_ident_call<'a>(s: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let after = s.strip_prefix(name)?;
    if after.first().is_some_and(|&c| is_ident_byte(c)) {
        return None;
    }
    let rest = trim_ascii(after);
    if rest.first() != Some(&b'(') || rest.last() != Some(&b')') {
        return None;
    }
    let mut depth = 0usize;
    for (idx, &ch) in rest.iter().enumerate() {
        if ch == b'(' { depth += 1; } else if ch == b')' {
            depth -= 1;
            if depth == 0 && idx + 1 != rest.len() { return None; }
        }
    }
    if depth == 0 { Some(&rest[1..rest.len() - 1]) } else { None }
}

fn split_top_level_commas(s: &[u8]) -> Vec<&[u8]> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0usize, 0);
    for (idx, &ch) in s.iter().enumerate() {
        match ch {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let p = trim_ascii(&s[start..idx]);
                if !p.is_empty() { out.push(p); }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = trim_ascii(&s[start..]);
    if !tail.is_empty() { out.push(tail); }
    out
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while s.first().is_some_and(u8::is_ascii_whitespace) { s = &s[1..]; }
    while s.last().is_some_and(u8::is_ascii_whitespace) { s = &s[..s.len() - 1]; }
    s
}

fn skip_annotated_item(code: &[u8], mut i: usize) -> usize {
    loop {
        while i < code.len() && code[i].is_ascii_whitespace() { i += 1; }
        if code.get(i) == Some(&b'#')
            && let Some((attr_end, _, _)) = parse_outer_attr(code, i)
        {
            i = attr_end;
            continue;
        }
        break;
    }
    let is_use = starts_with_use_item(code, i);
    let (mut paren, mut bracket, mut brace) = (0usize, 0usize, 0usize);
    while i < code.len() {
        match code[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => {
                brace = brace.saturating_sub(1);
                if !is_use && brace == 0 && paren == 0 && bracket == 0 { return i + 1; }
            }
            b';' if brace == 0 && paren == 0 && bracket == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    i
}

fn starts_with_use_item(code: &[u8], mut i: usize) -> bool {
    let w = read_ident_at(code, &mut i);
    if w == b"use" { return true; }
    if w != b"pub" { return false; }
    while i < code.len() && code[i].is_ascii_whitespace() { i += 1; }
    if code.get(i) == Some(&b'(') {
        let mut d = 1usize;
        i += 1;
        while i < code.len() && d > 0 {
            if code[i] == b'(' { d += 1; } else if code[i] == b')' { d -= 1; }
            i += 1;
        }
    }
    while i < code.len() && code[i].is_ascii_whitespace() { i += 1; }
    read_ident_at(code, &mut i) == b"use"
}

fn read_ident_at<'a>(code: &'a [u8], i: &mut usize) -> &'a [u8] {
    let start = *i;
    if code.get(*i).is_some_and(|&c| is_ident_start(c)) {
        *i += 1;
        while code.get(*i).is_some_and(|&c| is_ident_byte(c)) { *i += 1; }
    }
    &code[start..*i]
}

/// Tokenize stripped code bytes into identifiers, path punctuation, and delimiters.
pub fn tokenize(code: &[u8]) -> Vec<Token> {
    let (mut toks, mut line, mut i) = (Vec::new(), 1usize, 0);
    while i < code.len() {
        let c = code[i];
        if c == b'\n' { line += 1; i += 1; continue; }
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c == b'r' && code.get(i + 1) == Some(&b'#') && code.get(i + 2).is_some_and(|&b| is_ident_start(b)) {
            i += 2;
            let s = read_ident_at(code, &mut i);
            if let Ok(id) = std::str::from_utf8(s) {
                toks.push(Token { kind: TokKind::Ident(id.to_string()), line });
            }
            continue;
        }
        if is_ident_start(c) {
            let s = read_ident_at(code, &mut i);
            if let Ok(id) = std::str::from_utf8(s) {
                toks.push(Token { kind: TokKind::Ident(id.to_string()), line });
            }
            continue;
        }
        if c == b':' && code.get(i + 1) == Some(&b':') {
            toks.push(Token { kind: TokKind::ColonColon, line });
            i += 2;
            continue;
        }
        let kind = match c {
            b'{' => TokKind::LBrace,
            b'}' => TokKind::RBrace,
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b';' => TokKind::Semi,
            b',' => TokKind::Comma,
            b'*' => TokKind::Star,
            _ => TokKind::Other,
        };
        toks.push(Token { kind, line });
        i += 1;
    }
    toks
}

/// True if `toks[kw_idx]` is preceded by `pub` or `pub(...)` (e.g. `pub(crate)`, `pub(in ...)`).
pub fn has_pub_vis(toks: &[Token], kw_idx: usize) -> bool {
    if kw_idx == 0 {
        return false;
    }
    match &toks[kw_idx - 1].kind {
        TokKind::Ident(s) if s == "pub" => true,
        TokKind::RParen => {
            let (mut depth, mut j) = (1usize, kw_idx - 1);
            while j > 0 {
                j -= 1;
                match toks[j].kind {
                    TokKind::RParen => depth += 1,
                    TokKind::LParen => {
                        depth -= 1;
                        if depth == 0 {
                            return j > 0 && matches!(&toks[j - 1].kind, TokKind::Ident(s) if s == "pub");
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        _ => false,
    }
}

/// Extract top-level `mod` declarations, expanded `use` paths, and inline `::`-qualified paths
/// from a Rust source file (comments, strings, and `#[cfg(test)]` items stripped first).
pub fn extract_paths_and_mods(source: &str) -> FileScan {
    let toks = tokenize(&strip_cfg_test_items(&strip_to_code_only(source)));
    let mut scan = FileScan::default();
    let (mut brace_depth, mut i) = (0usize, 0);
    while i < toks.len() {
        match &toks[i].kind {
            TokKind::LBrace => { brace_depth += 1; i += 1; }
            TokKind::RBrace => { brace_depth = brace_depth.saturating_sub(1); i += 1; }
            TokKind::Ident(kw) if kw == "mod" && brace_depth == 0 => {
                if let Some(TokKind::Ident(name)) = toks.get(i + 1).map(|t| &t.kind)
                    && matches!(toks.get(i + 2).map(|t| &t.kind), Some(TokKind::Semi | TokKind::LBrace))
                {
                    scan.declared_mods.push(name.clone());
                }
                i += 1;
            }
            TokKind::Ident(kw) if kw == "use" => {
                let (is_pub, top_level) = (has_pub_vis(&toks, i), brace_depth == 0);
                i += 1;
                if matches!(toks.get(i).map(|t| &t.kind), Some(TokKind::ColonColon)) { i += 1; }
                let mut prefix = Vec::new();
                parse_use_tree(&toks, &mut i, &mut prefix, is_pub, top_level, &mut scan.paths);
                if matches!(toks.get(i).map(|t| &t.kind), Some(TokKind::Semi)) { i += 1; }
            }
            TokKind::Ident(first)
                if matches!(toks.get(i + 1).map(|t| &t.kind), Some(TokKind::ColonColon))
                    && matches!(toks.get(i + 2).map(|t| &t.kind), Some(TokKind::Ident(_))) =>
            {
                let line = toks[i].line;
                let mut segs = vec![first.clone()];
                i += 1;
                while matches!(toks.get(i).map(|t| &t.kind), Some(TokKind::ColonColon)) {
                    if let Some(TokKind::Ident(next)) = toks.get(i + 1).map(|t| &t.kind) {
                        segs.push(next.clone());
                        i += 2;
                    } else {
                        break;
                    }
                }
                scan.paths.push(ExtractedPath { line, segments: segs, from_use: false, is_pub: false, top_level: brace_depth == 0 });
            }
            _ => i += 1,
        }
    }
    scan
}

fn parse_use_tree(
    toks: &[Token],
    i: &mut usize,
    prefix: &mut Vec<String>,
    is_pub: bool,
    top_level: bool,
    out: &mut Vec<ExtractedPath>,
) {
    let Some(tok) = toks.get(*i) else { return };
    match &tok.kind {
        TokKind::Star => {
            let mut segs = prefix.clone();
            segs.push("*".to_string());
            out.push(ExtractedPath { line: tok.line, segments: segs, from_use: true, is_pub, top_level });
            *i += 1;
        }
        TokKind::LBrace => {
            *i += 1;
            while let Some(cur) = toks.get(*i) {
                match cur.kind {
                    TokKind::RBrace => { *i += 1; break; }
                    TokKind::Comma => *i += 1,
                    TokKind::Semi => break,
                    _ => {
                        let before = *i;
                        parse_use_tree(toks, i, prefix, is_pub, top_level, out);
                        if *i == before { *i += 1; }
                    }
                }
            }
        }
        TokKind::Ident(seg) => {
            let line = tok.line;
            *i += 1;
            if matches!(toks.get(*i).map(|t| &t.kind), Some(TokKind::ColonColon)) {
                *i += 1;
                prefix.push(seg.clone());
                parse_use_tree(toks, i, prefix, is_pub, top_level, out);
                prefix.pop();
            } else if seg == "self" {
                skip_optional_as(toks, i);
                if !prefix.is_empty() {
                    out.push(ExtractedPath { line, segments: prefix.clone(), from_use: true, is_pub, top_level });
                }
            } else {
                skip_optional_as(toks, i);
                let mut segs = prefix.clone();
                segs.push(seg.clone());
                out.push(ExtractedPath { line, segments: segs, from_use: true, is_pub, top_level });
            }
        }
        _ => {}
    }
}

fn skip_optional_as(toks: &[Token], i: &mut usize) {
    if matches!(toks.get(*i).map(|t| &t.kind), Some(TokKind::Ident(s)) if s == "as") {
        *i += 1;
        if matches!(toks.get(*i).map(|t| &t.kind), Some(TokKind::Ident(_))) { *i += 1; }
    }
}

/// True if a `kernels::...` path accesses GPU kernel/pipeline/dispatch APIs (rather than the
/// explicitly allowlisted host/OS/error/limit substrate).
pub fn is_gpu_kernels_dispatch_path(segs: &[String]) -> bool {
    if segs.first().map(String::as_str) != Some("kernels") {
        return false;
    }
    match segs.get(1).map(String::as_str) {
        Some("MAX_ROW") => false,
        Some("metal") => !matches!(
            segs.get(2).map(String::as_str),
            Some("Error" | "Result" | "sys" | "host" | "HostMem" | "ReadOnlyMap" | "Device" | "PAGE_SIZE")
        ),
        _ => true,
    }
}

fn is_ident_start(b: u8) -> bool { b.is_ascii_alphabetic() || b == b'_' }
fn is_ident_byte(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' }
