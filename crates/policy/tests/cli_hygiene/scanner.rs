//! Lexical Rust source scanners for `cli_hygiene` policy tests (`std`-only).
//! Handles normal strings, raw strings (`r"..."`, `r#"..."#`), char/byte-char literals
//! (`'"'`, `b'"'`, `'{'`, escapes, UTF-8 scalars, distinguishing lifetimes `'a`/`'static`),
//! nested block comments, `#[cfg(test)]` items and external test modules, and JSON lookup patterns.

use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(crate) fn is_flag_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// If `b[i]` starts a Rust char (`'x'`) or byte-char (`b'x'`) literal, return its exclusive end.
/// Returns `None` for lifetimes (`'a`, `'static`) and loop labels (`'outer:`).
pub(crate) fn skip_char_literal(b: &[u8], i: usize) -> Option<usize> {
    let n = b.len();
    let (is_byte, q) = if b[i] == b'\'' {
        (false, i)
    } else if b[i] == b'b'
        && i + 1 < n
        && b[i + 1] == b'\''
        && (i == 0 || !is_ident_byte(b[i - 1]))
    {
        (true, i + 1)
    } else {
        return None;
    };
    let j = q + 1;
    if j >= n || b[j] == b'\'' || b[j] == b'\n' || b[j] == b'\r' {
        return None;
    }
    if b[j] == b'\\' {
        if j + 1 >= n {
            return None;
        }
        match b[j + 1] {
            b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => {
                (j + 2 < n && b[j + 2] == b'\'').then_some(j + 3)
            }
            b'x' => (j + 4 < n
                && b[j + 2].is_ascii_hexdigit()
                && b[j + 3].is_ascii_hexdigit()
                && b[j + 4] == b'\'')
                .then_some(j + 5),
            b'u' if !is_byte => {
                if j + 2 >= n || b[j + 2] != b'{' {
                    return None;
                }
                let (mut k, mut hex) = (j + 3, 0usize);
                while k < n && b[k] != b'}' {
                    if b[k].is_ascii_hexdigit() {
                        hex += 1;
                    } else if b[k] != b'_' {
                        return None;
                    }
                    k += 1;
                }
                (hex >= 1 && k + 1 < n && b[k] == b'}' && b[k + 1] == b'\'').then_some(k + 2)
            }
            _ => None,
        }
    } else {
        let len = if b[j] < 0x80 {
            1
        } else if !is_byte {
            std::str::from_utf8(&b[j..]).ok()?.chars().next()?.len_utf8()
        } else {
            return None;
        };
        let end_q = j + len;
        (end_q < n && b[end_q] == b'\'').then_some(end_q + 1)
    }
}

fn raw_prefix_ok(b: &[u8], i: usize) -> bool {
    if i == 0 || !is_ident_byte(b[i - 1]) {
        return true;
    }
    matches!(b[i - 1], b'b' | b'c') && (i == 1 || !is_ident_byte(b[i - 2]))
}

/// If `b[i]` starts a normal `"..."` or raw `r#"..."#` Rust string literal, return its exclusive end.
pub(crate) fn skip_string_literal(b: &[u8], i: usize) -> Option<usize> {
    let n = b.len();
    if b[i] == b'"' {
        let mut j = i + 1;
        while j < n {
            if b[j] == b'\\' && j + 1 < n {
                j += 2;
            } else if b[j] == b'"' {
                return Some(j + 1);
            } else {
                j += 1;
            }
        }
        return Some(n);
    }
    if b[i] == b'r' && i + 1 < n && (b[i + 1] == b'"' || b[i + 1] == b'#') && raw_prefix_ok(b, i) {
        let mut j = i + 1;
        let mut hashes = 0usize;
        while j < n && b[j] == b'#' {
            hashes += 1;
            j += 1;
        }
        if j < n && b[j] == b'"' {
            j += 1;
            while j < n {
                if b[j] == b'"'
                    && j + hashes < n
                    && b[j + 1..j + 1 + hashes].iter().all(|&c| c == b'#')
                {
                    return Some(j + hashes + 1);
                }
                j += 1;
            }
            return Some(n);
        }
    }
    None
}

/// Skip a Rust char/byte-char literal or normal/raw string literal at `b[i]`.
pub(crate) fn skip_literal(b: &[u8], i: usize) -> Option<usize> {
    skip_char_literal(b, i).or_else(|| skip_string_literal(b, i))
}

fn unescape_rust_string(raw: &str) -> String {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            match b[i + 1] {
                b'\n' => {
                    i += 2;
                    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r') {
                        i += 1;
                    }
                }
                b'\r' if i + 2 < b.len() && b[i + 2] == b'\n' => {
                    i += 3;
                    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r') {
                        i += 1;
                    }
                }
                b'n' => { out.push(b'\n'); i += 2; }
                b'r' => { out.push(b'\r'); i += 2; }
                b't' => { out.push(b'\t'); i += 2; }
                b'0' => { out.push(0); i += 2; }
                b'x' if i + 3 < b.len()
                    && b[i + 2].is_ascii_hexdigit()
                    && b[i + 3].is_ascii_hexdigit() =>
                {
                    if let Ok(v) = u8::from_str_radix(&raw[i + 2..i + 4], 16)
                        && v < 0x80
                    {
                        out.push(v);
                    }
                    i += 4;
                }
                b'u' if i + 2 < b.len() && b[i + 2] == b'{' => {
                    let mut k = i + 3;
                    let mut hex = String::new();
                    while k < b.len() && b[k] != b'}' {
                        if b[k].is_ascii_hexdigit() {
                            hex.push(b[k] as char);
                        }
                        k += 1;
                    }
                    if k < b.len() && b[k] == b'}' {
                        if let Ok(cp) = u32::from_str_radix(&hex, 16)
                            && let Some(ch) = char::from_u32(cp)
                        {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        i = k + 1;
                    } else {
                        out.push(b'u');
                        i += 2;
                    }
                }
                other => { out.push(other); i += 2; }
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decode a normal `"..."` or raw `r#"..."#` string literal at `code[i..]`.
/// Returns `(decoded_content, exclusive_end)`.
pub(crate) fn decode_string_literal(code: &str, i: usize) -> Option<(String, usize)> {
    let b = code.as_bytes();
    let n = b.len();
    if b[i] == b'"' {
        let next = skip_string_literal(b, i)?;
        let inner = if next > i + 1 && b[next - 1] == b'"' {
            &code[i + 1..next - 1]
        } else {
            &code[i + 1..next]
        };
        return Some((unescape_rust_string(inner), next));
    }
    if b[i] == b'r' && i + 1 < n && (b[i + 1] == b'"' || b[i + 1] == b'#') && raw_prefix_ok(b, i) {
        let mut j = i + 1;
        let mut hashes = 0usize;
        while j < n && b[j] == b'#' {
            hashes += 1;
            j += 1;
        }
        if j < n && b[j] == b'"' {
            let content_start = j + 1;
            let next = skip_string_literal(b, i)?;
            let close_len = 1 + hashes;
            let content_end = if next >= content_start + close_len && b[next - close_len] == b'"' {
                next - close_len
            } else {
                next
            };
            return Some((code[content_start..content_end].to_string(), next));
        }
    }
    None
}

/// Strip `//` and nested `/* ... */` comments while preserving string/char literals and UTF-8 bytes.
pub(crate) fn strip_comments(text: &str) -> String {
    let b = text.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if let Some(next) = skip_literal(b, i) {
            out.extend_from_slice(&b[i..next]);
            i = next;
        } else if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let mut depth = 1usize;
            out.push(b' ');
            i += 2;
            while i < n && depth > 0 {
                if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push(b'\n');
                    }
                    i += 1;
                }
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

fn match_cfg_test_attr(b: &[u8], i: usize) -> Option<usize> {
    if b[i] != b'#' || i + 1 >= b.len() || b[i + 1] != b'[' {
        return None;
    }
    let mut j = i + 2;
    let mut compact = Vec::with_capacity(12);
    while j < b.len() && b[j] != b']' {
        if !b[j].is_ascii_whitespace() {
            compact.push(b[j]);
            if compact.len() > b"cfg(test)".len() {
                return None;
            }
        }
        j += 1;
    }
    (j < b.len() && b[j] == b']' && compact == b"cfg(test)").then_some(j + 1)
}

/// Remove comments and ONLY the specific item/block annotated with `#[cfg(test)]`, resuming
/// cleanly on subsequent production code (e.g. `#[cfg(test)] mod tests;` before `parse_args`).
pub(crate) fn non_test_code(text: &str) -> String {
    let stripped = strip_comments(text);
    let b = stripped.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if let Some(next) = skip_literal(b, i) {
            out.extend_from_slice(&b[i..next]);
            i = next;
        } else if let Some(after_attr) = match_cfg_test_attr(b, i) {
            out.extend(b[i..after_attr].iter().copied().filter(|&c| c == b'\n'));
            i = after_attr;
            let (mut attr_brackets, mut brace_depth, mut in_braces) = (0i32, 0i32, false);
            while i < n {
                if let Some(next) = skip_literal(b, i) {
                    out.extend(b[i..next].iter().copied().filter(|&c| c == b'\n'));
                    i = next;
                    continue;
                }
                let c = b[i];
                if c == b'\n' {
                    out.push(b'\n');
                }
                if in_braces {
                    if c == b'{' {
                        brace_depth += 1;
                    } else if c == b'}' {
                        brace_depth -= 1;
                        if brace_depth <= 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                } else if attr_brackets > 0 {
                    attr_brackets += i32::from(c == b'[') - i32::from(c == b']');
                    i += 1;
                } else if c == b'#' && i + 1 < n && b[i + 1] == b'[' {
                    attr_brackets = 1;
                    i += 2;
                } else if c == b';' {
                    i += 1;
                    break;
                } else if c == b'{' {
                    in_braces = true;
                    brace_depth = 1;
                    i += 1;
                } else {
                    i += 1;
                }
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

pub(crate) struct ConstItem {
    pub(crate) name: String,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) brace_depth: usize,
}

/// Locate `const <NAME> ... ;` items in comment-stripped code, tracking enclosing `brace_depth`.
pub(crate) fn find_const_items(code: &str) -> Vec<ConstItem> {
    let (b, n) = (code.as_bytes(), code.len());
    let mut items = Vec::new();
    let mut i = 0;
    let mut outer_brace_depth = 0usize;
    while i < n {
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        if b[i] == b'{' {
            outer_brace_depth += 1;
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            outer_brace_depth = outer_brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        let prev_non_ws = b[..i].iter().rposition(|c| !c.is_ascii_whitespace()).map(|p| b[p]);
        let at_const = b[i..].starts_with(b"const")
            && (i == 0 || !is_ident_byte(b[i - 1]))
            && !matches!(prev_non_ws, Some(b'<' | b',' | b'*' | b':'))
            && i + 5 < n
            && b[i + 5].is_ascii_whitespace();
        if at_const {
            let start = i;
            let mut j = i + 5;
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < n && is_ident_byte(b[j]) {
                j += 1;
            }
            let name = &code[name_start..j];
            let mut after_name = j;
            while after_name < n && b[after_name].is_ascii_whitespace() {
                after_name += 1;
            }
            if !name.is_empty() && name != "fn" && after_name < n && b[after_name] == b':' {
                let mut k = after_name + 1;
                let mut inner_brace_depth = 0usize;
                while k < n {
                    if let Some(next) = skip_literal(b, k) {
                        k = next;
                        continue;
                    }
                    if b[k] == b'{' {
                        inner_brace_depth += 1;
                    } else if b[k] == b'}' {
                        if inner_brace_depth == 0 {
                            break;
                        }
                        inner_brace_depth -= 1;
                    } else if b[k] == b';' && inner_brace_depth == 0 {
                        items.push(ConstItem {
                            name: name.to_string(),
                            start,
                            end: k + 1,
                            brace_depth: outer_brace_depth,
                        });
                        i = k + 1;
                        break;
                    }
                    k += 1;
                }
                if k < n && b[k] == b';' {
                    continue;
                }
            }
        }
        i += 1;
    }
    items
}

/// Extract string literal text ONLY from the explicitly named top-level (`brace_depth == 0`)
/// `const` items in `code`. Panics if any requested constant name is missing or ambiguous.
pub(crate) fn extract_help_consts(code: &str, const_names: &[&str]) -> String {
    let items = find_const_items(code);
    let mut combined = String::new();
    for &wanted in const_names {
        let matches: Vec<&ConstItem> = items
            .iter()
            .filter(|item| item.brace_depth == 0 && item.name == wanted)
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "expected exactly 1 top-level HELP constant `{wanted}`, found {}",
            matches.len()
        );
        let item = matches[0];
        let slice = &code[item.start..item.end];
        let b = slice.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if let Some(next) = skip_char_literal(b, i) {
                i = next;
            } else if let Some((decoded, next)) = decode_string_literal(slice, i) {
                combined.push_str(&decoded);
                combined.push('\n');
                i = next;
            } else {
                i += 1;
            }
        }
    }
    combined
}

fn normalize_standalone_long_flag(lit: &str) -> Option<&str> {
    let trimmed = lit.strip_suffix('=').unwrap_or(lit);
    let rest = trimmed.strip_prefix("--")?;
    let mut bytes = rest.bytes();
    let first = bytes.next()?;
    if first.is_ascii_lowercase()
        && bytes.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    {
        Some(trimmed)
    } else {
        None
    }
}

fn is_str_ref_ty(ty: &str) -> bool {
    let Some(rest) = ty.trim().strip_prefix('&') else {
        return false;
    };
    let rest = rest.trim_start();
    let rest = match rest.strip_prefix("'static") {
        Some(r) if r.bytes().next().is_some_and(|b| b.is_ascii_whitespace()) => r.trim_start(),
        _ => rest,
    };
    rest == "str"
}

/// Extract top-level (`brace_depth == 0`) `const <NAME>: &str = "--..."` long-flag bindings
/// from comment- and `#[cfg(test)]`-stripped source.
pub(crate) fn extract_flag_consts(code: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for item in find_const_items(code) {
        if item.brace_depth != 0 {
            continue;
        }
        let slice = &code[item.start..item.end];
        let Some(colon) = slice.find(':') else {
            continue;
        };
        let rest = &slice[colon + 1..slice.len().saturating_sub(1)];
        let Some((ty, rhs)) = rest.split_once('=') else {
            continue;
        };
        if !is_str_ref_ty(ty) {
            continue;
        }
        let rhs = rhs.trim();
        if !rhs.is_empty()
            && let Some((decoded, next)) = decode_string_literal(rhs, 0)
            && rhs[next..].trim().is_empty()
            && let Some(flag) = normalize_standalone_long_flag(&decoded)
        {
            out.insert(item.name, flag.to_string());
        }
    }
    out
}

/// Match `flags::<NAME>` at `code[i..]` with ASCII + UTF-8 identifier-boundary checks and
/// without a trailing `::` (module path segment).
fn match_flags_const_ref(code: &str, i: usize) -> Option<(&str, usize)> {
    let (b, n) = (code.as_bytes(), code.len());
    if !b[i..].starts_with(b"flags") {
        return None;
    }
    if i > 0 && (is_ident_byte(b[i - 1]) || b[i - 1] >= 0x80 || b[i - 1] == b'\'') {
        return None;
    }
    let mut j = i + 5;
    if j < n && (is_ident_byte(b[j]) || b[j] >= 0x80) {
        return None;
    }
    while j < n && b[j].is_ascii_whitespace() {
        j += 1;
    }
    if j + 1 >= n || b[j] != b':' || b[j + 1] != b':' {
        return None;
    }
    j += 2;
    while j < n && b[j].is_ascii_whitespace() {
        j += 1;
    }
    let name_start = j;
    while j < n && is_ident_byte(b[j]) {
        j += 1;
    }
    if j == name_start || (j < n && b[j] >= 0x80) {
        return None;
    }
    let mut after = j;
    while after < n && b[after].is_ascii_whitespace() {
        after += 1;
    }
    if after + 1 < n && b[after] == b':' && b[after + 1] == b':' {
        return None;
    }
    Some((&code[name_start..j], j))
}

/// Count standalone `"--[a-z][a-z0-9-]*=?"` (normal or raw) literals and resolved
/// `flags::<NAME>` references outside top-level `const *HELP*/*USAGE*`.
pub(crate) fn extract_parsed_long_flag_counts_with_consts(
    code: &str,
    flag_consts: &BTreeMap<String, String>,
) -> BTreeMap<String, usize> {
    let skip: Vec<(usize, usize)> = find_const_items(code)
        .into_iter()
        .filter(|item| item.brace_depth == 0 && (item.name.contains("HELP") || item.name.contains("USAGE")))
        .map(|item| (item.start, item.end))
        .collect();
    let mut counts = BTreeMap::new();
    let (b, n) = (code.as_bytes(), code.len());
    let mut i = 0;
    while i < n {
        if let Some((_, end)) = skip.iter().find(|&&(s, e)| i >= s && i < e) {
            i = *end;
            continue;
        }
        if let Some(next) = skip_char_literal(b, i) {
            i = next;
        } else if let Some((decoded, next)) = decode_string_literal(code, i) {
            if let Some(flag) = normalize_standalone_long_flag(&decoded) {
                *counts.entry(flag.to_string()).or_insert(0) += 1;
            }
            i = next;
        } else if !flag_consts.is_empty()
            && let Some((name, next)) = match_flags_const_ref(code, i)
        {
            if let Some(flag) = flag_consts.get(name) {
                *counts.entry(flag.clone()).or_insert(0) += 1;
            }
            i = next;
        } else {
            i += 1;
        }
    }
    counts
}

/// Count standalone `"--[a-z][a-z0-9-]*=?"` (normal or raw) literals outside top-level `const *HELP*/*USAGE*`.
pub(crate) fn extract_parsed_long_flag_counts(code: &str) -> BTreeMap<String, usize> {
    extract_parsed_long_flag_counts_with_consts(code, &BTreeMap::new())
}

pub(crate) fn extract_parsed_long_flags(code: &str) -> BTreeSet<String> {
    extract_parsed_long_flag_counts(code).into_keys().collect()
}

pub(crate) fn extract_parsed_long_flags_with_consts(
    code: &str,
    flag_consts: &BTreeMap<String, String>,
) -> BTreeSet<String> {
    extract_parsed_long_flag_counts_with_consts(code, flag_consts).into_keys().collect()
}

pub(crate) fn contains_flag_token(hay: &str, needle: &str) -> bool {
    let (hb, nb) = (hay.as_bytes(), needle.as_bytes());
    if nb.is_empty() || nb.len() > hb.len() {
        return false;
    }
    let mut pos = 0;
    while let Some(idx) = hay[pos..].find(needle) {
        let (start, end) = (pos + idx, pos + idx + nb.len());
        let left_ok = start == 0 || !is_flag_word_byte(hb[start - 1]);
        let right_ok = end == hb.len() || !is_flag_word_byte(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        pos = start + 1;
    }
    false
}

pub(crate) fn help_documents_flag(help: &str, flag: &str) -> bool {
    if contains_flag_token(help, flag) {
        return true;
    }
    if let Some(stem) = flag.strip_prefix("--no-").or_else(|| flag.strip_prefix("--")) {
        return contains_flag_token(help, &format!("--[no-]{stem}"));
    }
    false
}

/// Extract `{ ... }` body of `fn <fn_name>` with exact identifier word boundaries,
/// skipping string and char literals.
pub(crate) fn extract_fn_body<'a>(code: &'a str, fn_name: &str) -> &'a str {
    let (b, n) = (code.as_bytes(), code.len());
    let mut i = 0;
    let mut after_name = None;
    while i < n {
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        if b[i..].starts_with(b"fn")
            && (i == 0 || !is_ident_byte(b[i - 1]))
            && i + 2 < n
            && b[i + 2].is_ascii_whitespace()
        {
            let mut j = i + 2;
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            let name_start = j;
            while j < n && is_ident_byte(b[j]) {
                j += 1;
            }
            if &code[name_start..j] == fn_name
                && j < n
                && (b[j].is_ascii_whitespace() || b[j] == b'(' || b[j] == b'<')
            {
                let mut k = j;
                while k < n && b[k] != b'{' && b[k] != b';' {
                    k = skip_literal(b, k).unwrap_or(k + 1);
                }
                if k < n && b[k] == b'{' {
                    after_name = Some(k);
                    break;
                }
                i = k;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    let mut i = after_name.unwrap_or_else(|| panic!("missing `fn {fn_name}`"));
    let open = i;
    let mut depth = 0i32;
    while i < n {
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        depth += i32::from(b[i] == b'{') - i32::from(b[i] == b'}');
        if depth == 0 {
            return &code[open..=i];
        }
        i += 1;
    }
    panic!("unclosed body for `fn {fn_name}`");
}

/// Split `s` on `sep` outside string and char literals.
pub(crate) fn split_outside_quotes(s: &str, sep: u8) -> Vec<&str> {
    let b = s.as_bytes();
    let (mut out, mut start, mut i) = (Vec::new(), 0usize, 0usize);
    while i < b.len() {
        if let Some(next) = skip_literal(b, i) {
            i = next;
        } else if b[i] == sep {
            out.push(&s[start..i]);
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    out.push(&s[start..]);
    out
}
