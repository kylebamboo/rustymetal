//! Lightweight Rust lexical scanners and tokenizer for `gauge_lint` (`std`-only).

pub(crate) fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(crate) fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

pub(crate) fn bare_ident(ident: &str) -> &str {
    ident.strip_prefix("r#").unwrap_or(ident)
}

/// Parse a Rust identifier (plain `ident` or raw `r#ident`) at the start of `s`.
/// Returns `(ident, rest)` preserving any leading `r#`.
pub(crate) fn parse_rust_ident(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    if bytes.starts_with(b"r#") {
        let rest = &bytes[2..];
        if !rest.first().is_some_and(|&b| is_ident_start(b)) {
            return None;
        }
        let len = rest.iter().take_while(|&&b| is_ident(b)).count();
        return Some((&s[..2 + len], &s[2 + len..]));
    }
    if !bytes.first().is_some_and(|&b| is_ident_start(b)) {
        return None;
    }
    let len = bytes.iter().take_while(|&&b| is_ident(b)).count();
    Some((&s[..len], &s[len..]))
}

pub(crate) fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    i
}

pub(crate) fn scan_raw_str(bytes: &[u8], i: usize) -> Option<usize> {
    if i > 0 && is_ident(bytes[i - 1]) {
        return None;
    }
    let mut j = match (bytes.get(i), bytes.get(i + 1)) {
        (Some(b'b' | b'c'), Some(b'r')) => i + 2,
        (Some(b'r'), _) => i + 1,
        _ => return None,
    };
    let mut hashes = 0usize;
    while bytes.get(j) == Some(&b'#') {
        hashes += 1;
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < bytes.len() {
        if bytes[j] == b'"'
            && j + hashes < bytes.len()
            && bytes[j + 1..=j + hashes].iter().all(|&c| c == b'#')
        {
            return Some(j + 1 + hashes);
        }
        j += 1;
    }
    Some(bytes.len())
}

pub(crate) fn scan_quoted_str(bytes: &[u8], i: usize) -> Option<usize> {
    let mut j = match (bytes.get(i), bytes.get(i + 1)) {
        (Some(b'b' | b'c'), Some(b'"')) if i == 0 || !is_ident(bytes[i - 1]) => i + 2,
        (Some(b'"'), _) => i + 1,
        _ => return None,
    };
    while j < bytes.len() {
        let c = bytes[j];
        j += 1;
        if c == b'\\' && j < bytes.len() {
            j += 1;
        } else if c == b'"' {
            return Some(j);
        }
    }
    Some(bytes.len())
}

pub(crate) fn scan_char_lit(bytes: &[u8], i: usize) -> Option<usize> {
    let mut j = match (bytes.get(i), bytes.get(i + 1)) {
        (Some(b'b'), Some(b'\'')) if i == 0 || !is_ident(bytes[i - 1]) => i + 2,
        (Some(b'\''), _) => i + 1,
        _ => return None,
    };
    if j >= bytes.len() || bytes[j] == b'\n' {
        return None;
    }
    if bytes[j] == b'\\' {
        j += 1;
        if bytes.get(j) == Some(&b'u') && bytes.get(j + 1) == Some(&b'{') {
            j += 2;
            while j < bytes.len() && bytes[j] != b'}' && bytes[j] != b'\n' {
                j += 1;
            }
            return (bytes.get(j) == Some(&b'}') && bytes.get(j + 1) == Some(&b'\'')).then_some(j + 2);
        }
        if bytes.get(j) == Some(&b'x') && bytes.get(j + 3) == Some(&b'\'') {
            return Some(j + 4);
        }
        return (bytes.get(j + 1) == Some(&b'\'')).then_some(j + 2);
    }
    let ch_len = match bytes[j] {
        0..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => return None,
    };
    (bytes.get(j + ch_len) == Some(&b'\'')).then_some(j + ch_len + 1)
}

pub(crate) fn scan_literal(bytes: &[u8], i: usize) -> Option<usize> {
    scan_raw_str(bytes, i).or_else(|| scan_quoted_str(bytes, i)).or_else(|| scan_char_lit(bytes, i))
}

/// Find the closing delimiter matching `bytes[open_idx] == open` (skipping string/char literals).
pub(crate) fn find_balanced(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    if bytes.get(open_idx) != Some(&open) {
        return None;
    }
    let (mut i, mut depth) = (open_idx, 0usize);
    while i < bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Strip `//` and nested `/* ... */` comments (preserving exact 1-based line numbering).
/// When `blank_literals` is `true`, string and char literals become spaces/newlines.
fn strip_lex(text: &str, blank_literals: bool) -> String {
    let bytes = text.as_bytes();
    let (mut out, mut i) = (String::with_capacity(bytes.len()), 0usize);
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            out.push(' ');
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            continue;
        }
        if let Some(end) = scan_literal(bytes, i) {
            if blank_literals {
                for &c in &bytes[i..end] {
                    out.push(if c == b'\n' { '\n' } else { ' ' });
                }
            } else {
                out.push_str(&text[i..end]);
            }
            i = end;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub(crate) fn strip_comments(text: &str) -> String {
    strip_lex(text, false)
}

pub(crate) fn strip_comments_and_strings(text: &str) -> String {
    strip_lex(text, true)
}

/// Remove `#[cfg(test)]`-annotated items (preserving `\n` for exact 1-based line numbers).
pub(crate) fn strip_cfg_test_items(code: &str) -> String {
    let bytes = code.as_bytes();
    let (mut out, mut i) = (String::with_capacity(bytes.len()), 0usize);
    let push_nl = |dst: &mut String, sl: &[u8]| dst.extend(sl.iter().filter(|&&c| c == b'\n').map(|_| '\n'));
    while i < bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            out.push_str(&code[i..end]);
            i = end;
            continue;
        }
        if bytes[i] == b'#' {
            let b_open = skip_ws(bytes, i + 1);
            if let Some(b_close) = find_balanced(bytes, b_open, b'[', b']') {
                let inner: String = code[b_open + 1..b_close].chars().filter(|c| !c.is_whitespace()).collect();
                if inner == "cfg(test)" {
                    push_nl(&mut out, &bytes[i..=b_close]);
                    i = b_close + 1;
                    while i < bytes.len() {
                        if let Some(end) = scan_literal(bytes, i) {
                            push_nl(&mut out, &bytes[i..end]);
                            i = end;
                            continue;
                        }
                        if bytes[i] == b'#'
                            && bytes.get(skip_ws(bytes, i + 1)) == Some(&b'[')
                            && let Some(end) = find_balanced(bytes, skip_ws(bytes, i + 1), b'[', b']')
                        {
                            push_nl(&mut out, &bytes[i..=end]);
                            i = end + 1;
                            continue;
                        }
                        if bytes[i] == b'{' {
                            let end = find_balanced(bytes, i, b'{', b'}').map_or(bytes.len(), |c| c + 1);
                            push_nl(&mut out, &bytes[i..end]);
                            i = end;
                            break;
                        }
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        let done = bytes[i] == b';';
                        i += 1;
                        if done {
                            break;
                        }
                    }
                    continue;
                }
            }
        }
        let ch = code[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract the brace-balanced `{ ... }` body following `anchor` (word-boundary matched).
pub(crate) fn extract_brace_block(code_no_comments: &str, anchor: &str) -> Result<String, String> {
    let (bytes, abytes) = (code_no_comments.as_bytes(), anchor.as_bytes());
    let (mut i, mut found) = (0usize, None);
    while i + abytes.len() <= bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i..].starts_with(abytes)
            && (i == 0 || !is_ident(bytes[i - 1]))
            && bytes.get(i + abytes.len()).is_none_or(|&b| !is_ident(b))
        {
            found = Some(i + abytes.len());
            break;
        }
        i += 1;
    }
    let mut i = found.ok_or_else(|| format!("could not locate `{anchor}`"))?;
    while i < bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == b';' {
            return Err(format!("found `;` before `{{` after `{anchor}`"));
        }
        if bytes[i] == b'{' {
            let close = find_balanced(bytes, i, b'{', b'}')
                .ok_or_else(|| format!("unclosed `{{` for `{anchor}`"))?;
            return Ok(code_no_comments[i..=close].to_string());
        }
        i += 1;
    }
    Err(format!("could not locate opening `{{` for `{anchor}`"))
}

pub(crate) fn extract_string_literals(code: &str) -> Vec<String> {
    let (bytes, mut out, mut i) = (code.as_bytes(), Vec::new(), 0usize);
    while i < bytes.len() {
        if let Some(end) = scan_raw_str(bytes, i) {
            if let (Some(q1), Some(q2)) = (code[i..end].find('"'), code[i..end].rfind('"')) {
                out.push(code[i + q1 + 1..i + q2].to_string());
            }
            i = end;
        } else if let Some(end) = scan_quoted_str(bytes, i) {
            if let Some(q1) = code[i..end].find('"') {
                out.push(code[i + q1 + 1..end - 1].to_string());
            }
            i = end;
        } else if let Some(end) = scan_char_lit(bytes, i) {
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// Split `s` on top-level commas (ignoring string/char literals and nested delimiters),
/// dropping an optional trailing empty segment after a trailing comma.
pub(crate) fn split_top_level_commas(s: &str) -> Vec<&str> {
    let (bytes, mut out, mut start, mut i, mut depth) = (s.as_bytes(), Vec::new(), 0usize, 0usize, 0usize);
    while i < bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == b'-' && bytes.get(i + 1) == Some(&b'>') {
            i += 2;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b')' | b']' | b'}' | b'>' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < s.len() && !s[start..].trim().is_empty() {
        out.push(&s[start..]);
    }
    out
}

pub(crate) fn contains_field_access(code: &str, field: &str) -> bool {
    let (bytes, target_bare) = (code.as_bytes(), bare_ident(field));
    (0..bytes.len()).any(|i| {
        bytes[i] == b'.'
            && (i == 0 || bytes[i - 1] != b'.')
            && bytes.get(i + 1) != Some(&b'.')
            && {
                let j = skip_ws(bytes, i + 1);
                parse_rust_ident(&code[j..]).is_some_and(|(ident, _)| bare_ident(ident) == target_bare)
            }
    })
}

pub(crate) fn contains_call(code: &str, name: &str) -> bool {
    let (bytes, nb) = (code.as_bytes(), name.as_bytes());
    (0..=bytes.len().saturating_sub(nb.len())).any(|i| {
        bytes[i..].starts_with(nb)
            && (i == 0 || !is_ident(bytes[i - 1]))
            && bytes.get(skip_ws(bytes, i + nb.len())) == Some(&b'(')
    })
}

/// Tokenize comment- and string-stripped Rust code into identifiers, literals, and punctuators.
pub(crate) fn tokenize_code(code: &str) -> Vec<String> {
    let bytes = code.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0usize);
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if let Some((ident, _)) = parse_rust_ident(&code[i..]) {
            out.push(ident.to_string());
            i += ident.len();
            continue;
        }
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(code[start..i].to_string());
            continue;
        }
        if bytes[i..].starts_with(b"::")
            || bytes[i..].starts_with(b"->")
            || bytes[i..].starts_with(b">=")
            || bytes[i..].starts_with(b"<=")
            || bytes[i..].starts_with(b"==")
            || bytes[i..].starts_with(b"!=")
            || bytes[i..].starts_with(b"&&")
            || bytes[i..].starts_with(b"||")
        {
            out.push(code[i..i + 2].to_string());
            i += 2;
            continue;
        }
        let ch = code[i..].chars().next().unwrap();
        out.push(ch.to_string());
        i += ch.len_utf8();
    }
    out
}
