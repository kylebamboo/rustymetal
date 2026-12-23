#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Mechanical test-hygiene & path-leak policy checks (std only).
//! Guards against NaN-swallowing float reductions, silent non-`#[ignore]` skips, and `/Users/` leaks.

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                continue;
            }
            files(&p, ext, out);
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

fn rust_sources() -> Vec<(String, String)> {
    let mut v = vec![];
    files(&root().join("crates"), "rs", &mut v);
    v.retain(|f| rel(f) != "crates/policy/tests/test_hygiene.rs");
    v.into_iter().map(|f| (rel(&f), fs::read_to_string(&f).unwrap())).collect()
}

fn report(violations: Vec<String>, rule: &str) {
    assert!(violations.is_empty(), "{rule}:\n  {}", violations.join("\n  "));
}

fn line_at(text: &str, byte_idx: usize) -> usize {
    1 + text.as_bytes()[..byte_idx.min(text.len())].iter().filter(|&&b| b == b'\n').count()
}

fn strip_comments_and_literals(text: &str) -> (String, String) {
    let b = text.as_bytes();
    let n = b.len();
    let (mut ws, mut co, mut i) = (Vec::with_capacity(n), Vec::with_capacity(n), 0);
    while i < n {
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                ws.push(b' ');
                co.push(b' ');
                i += 1;
            }
            continue;
        }
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let mut depth = 1usize;
            ws.extend_from_slice(b"  ");
            co.extend_from_slice(b"  ");
            i += 2;
            while i < n && depth > 0 {
                if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                    depth += 1;
                    ws.extend_from_slice(b"  ");
                    co.extend_from_slice(b"  ");
                    i += 2;
                } else if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                    depth -= 1;
                    ws.extend_from_slice(b"  ");
                    co.extend_from_slice(b"  ");
                    i += 2;
                } else {
                    let ch = if b[i] == b'\n' { b'\n' } else { b' ' };
                    ws.push(ch);
                    co.push(ch);
                    i += 1;
                }
            }
            continue;
        }
        if b[i] == b'r' && i + 1 < n && (b[i + 1] == b'"' || b[i + 1] == b'#') {
            let prev_ident = i > 0 && is_ident_byte(b[i - 1]) && b[i - 1] != b'b' && b[i - 1] != b'c';
            if !prev_ident {
                let mut j = i + 1;
                let mut hashes = 0usize;
                while j < n && b[j] == b'#' { hashes += 1; j += 1; }
                if j < n && b[j] == b'"' {
                    while i <= j { ws.push(b[i]); co.push(b[i]); i += 1; }
                    while i < n {
                        if b[i] == b'"' && i + hashes < n && b[i + 1..=i + hashes].iter().all(|&c| c == b'#') {
                            for _ in 0..=hashes { ws.push(b[i]); co.push(b[i]); i += 1; }
                            break;
                        }
                        ws.push(b[i]);
                        co.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                        i += 1;
                    }
                    continue;
                }
            }
        }
        if b[i] == b'"' {
            ws.push(b'"');
            co.push(b'"');
            i += 1;
            while i < n {
                let c = b[i];
                ws.push(c);
                if c == b'"' { co.push(b'"'); i += 1; break; }
                co.push(if c == b'\n' { b'\n' } else { b' ' });
                i += 1;
                if c == b'\\' && i < n {
                    ws.push(b[i]);
                    co.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
            continue;
        }
        if b[i] == b'\'' {
            if i + 1 < n && b[i + 1] == b'\\' {
                let mut k = i + 3;
                while k < (i + 14).min(n) && b[k - 1] != b'\n' && b[k] != b'\'' { k += 1; }
                if k < n && b[k] == b'\'' {
                    ws.push(b'\''); co.push(b'\'');
                    for &ch in &b[i + 1..k] { ws.push(ch); co.push(b' '); }
                    ws.push(b'\''); co.push(b'\'');
                    i = k + 1;
                    continue;
                }
            } else if i + 1 < n
                && b[i + 1] != b'\''
                && b[i + 1] != b'\n'
                && let Some(ch) = text[i + 1..].chars().next()
            {
                let clen = ch.len_utf8();
                if i + 1 + clen < n && b[i + 1 + clen] == b'\'' {
                    ws.push(b'\''); co.push(b'\'');
                    ws.extend_from_slice(&b[i + 1..i + 1 + clen]);
                    co.resize(co.len() + clen, b' ');
                    ws.push(b'\''); co.push(b'\'');
                    i += 2 + clen;
                    continue;
                }
            }
        }
        ws.push(b[i]);
        co.push(b[i]);
        i += 1;
    }
    (String::from_utf8(ws).unwrap(), String::from_utf8(co).unwrap())
}

fn is_ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn contains_word_bytes(hay: &[u8], word: &[u8]) -> bool {
    if word.is_empty() || hay.len() < word.len() { return false; }
    let mut i = 0;
    while i + word.len() <= hay.len() {
        if &hay[i..i + word.len()] == word {
            let left_ok = i == 0 || !is_ident_byte(hay[i - 1]);
            let right_ok = i + word.len() == hay.len() || !is_ident_byte(hay[i + word.len()]);
            if left_ok && right_ok { return true; }
        }
        i += 1;
    }
    false
}

fn attr_is_test_scope(attr_bytes: &[u8]) -> bool {
    let compact: Vec<u8> = attr_bytes.iter().copied().filter(|c| !c.is_ascii_whitespace()).collect();
    if compact == b"test" || compact.ends_with(b"::test") { return true; }
    compact.starts_with(b"cfg(") && compact.ends_with(b")") && contains_word_bytes(&compact[4..compact.len() - 1], b"test")
}

fn mask_to_test_code_only(rel_path: &str, code_only: &str) -> String {
    if rel_path.contains("/tests/") || rel_path.ends_with("/tests.rs") || rel_path.ends_with("/region_tests.rs") {
        return code_only.to_string();
    }
    let b = code_only.as_bytes();
    let mut out: Vec<u8> = b.iter().map(|&c| if c == b'\n' { b'\n' } else { b' ' }).collect();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'#' && i + 1 < b.len() && b[i + 1] == b'[' {
            let Some(end_attr) = find_matching_delim(b, i + 1, b'[', b']') else { i += 1; continue };
            if attr_is_test_scope(&b[i + 2..end_attr]) {
                let span_start = i;
                i = end_attr + 1;
                let mut attr_brackets = 0i32;
                while i < b.len() {
                    let c = b[i];
                    if attr_brackets > 0 {
                        if c == b'[' { attr_brackets += 1; } else if c == b']' { attr_brackets -= 1; }
                        i += 1;
                    } else if c == b'#' && i + 1 < b.len() && b[i + 1] == b'[' {
                        attr_brackets = 1;
                        i += 2;
                    } else if c == b';' {
                        i += 1;
                        break;
                    } else if c == b'{' {
                        let mut depth = 1i32;
                        i += 1;
                        while i < b.len() && depth > 0 {
                            if b[i] == b'{' { depth += 1; } else if b[i] == b'}' { depth -= 1; }
                            i += 1;
                        }
                        out[span_start..i].copy_from_slice(&b[span_start..i]);
                        break;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            i = end_attr + 1;
            continue;
        }
        i += 1;
    }
    String::from_utf8(out).unwrap()
}

fn find_matching_delim(s: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 1i32;
    let mut i = open_idx + 1;
    while i < s.len() {
        if s[i] == open {
            depth += 1;
        } else if s[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn split_top_level_comma(args: &str) -> Option<(&str, &str)> {
    let b = args.as_bytes();
    let (mut p, mut br, mut bc) = (0i32, 0i32, 0i32);
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' => p += 1,
            b')' => p -= 1,
            b'[' => br += 1,
            b']' => br -= 1,
            b'{' => bc += 1,
            b'}' => bc -= 1,
            b',' if p == 0 && br == 0 && bc == 0 => return Some((&args[..i], &args[i + 1..])),
            _ => {}
        }
    }
    None
}

fn is_float_seed(init: &str) -> bool {
    let t = init.trim().trim_start_matches('-');
    let starts_float_lit = t.as_bytes().first().is_some_and(u8::is_ascii_digit)
        && (t.contains('.') || t.contains("f32") || t.contains("f64"));
    starts_float_lit
        || t.contains("f32::")
        || t.contains("f64::")
        || t.ends_with("as f32")
        || t.ends_with("as f64")
}

fn closure_uses_acc_minmax(step: &str) -> bool {
    let t = step.trim();
    let Some(bar0) = t.find('|') else { return false };
    let rest = &t[bar0 + 1..];
    let Some(bar1) = rest.find('|') else { return false };
    let params = &rest[..bar1];
    let body: String = rest[bar1 + 1..].chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let Some(first) = params.split(',').next().map(str::trim) else { return false };
    let binding = first.split(':').next().unwrap_or(first).trim();
    let acc = binding.strip_prefix("mut").filter(|s| s.starts_with(char::is_whitespace)).unwrap_or(binding).trim();
    let acc = acc.trim_start_matches('&').trim();
    !acc.is_empty()
        && acc.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && (body.contains(&format!("{acc}.max("))
            || body.contains(&format!("{acc}.min("))
            || body.contains(&format!(".max({acc})"))
            || body.contains(&format!(".min({acc})")))
}

fn blank_nested_fns_and_closures(body: &str) -> String {
    let b = body.as_bytes();
    let mut out = b.to_vec();
    let prev_non_ws = |idx: usize| -> Option<u8> {
        b[..idx].iter().copied().rev().find(|c| !c.is_ascii_whitespace())
    };
    let prev_word_is_move = |idx: usize| -> bool {
        let mut end = idx;
        while end > 0 && b[end - 1].is_ascii_whitespace() { end -= 1; }
        end >= 4 && &b[end - 4..end] == b"move" && (end == 4 || !is_ident_byte(b[end - 5]))
    };
    let blank_span = |buf: &mut [u8], lo: usize, hi: usize| {
        for ch in &mut buf[lo..=hi] { if *ch != b'\n' { *ch = b' '; } }
    };
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"fn")
            && (i == 0 || !is_ident_byte(b[i - 1]))
            && (i + 2 < b.len() && b[i + 2].is_ascii_whitespace())
            && prev_non_ws(i) != Some(b'>')
        {
            let mut j = i + 2;
            while j < b.len() && b[j] != b'{' && b[j] != b';' { j += 1; }
            if j < b.len() && b[j] == b'{' && let Some(end) = find_matching_delim(b, j, b'{', b'}') {
                blank_span(&mut out, i, end);
                i = end + 1;
                continue;
            }
        }
        if b[i] == b'|' {
            let ok_prefix = matches!(prev_non_ws(i), None | Some(b'(' | b',' | b'=' | b'{' | b';' | b':'))
                || prev_word_is_move(i);
            if ok_prefix {
                let close_bar = if i + 1 < b.len() && b[i + 1] == b'|' {
                    Some(i + 1)
                } else {
                    b[i + 1..].iter().position(|&c| c == b'|' || c == b'\n' || c == b';')
                        .and_then(|off| (b[i + 1 + off] == b'|').then_some(i + 1 + off))
                };
                if let Some(cb) = close_bar {
                    let mut j = cb + 1;
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if b[j..].starts_with(b"->") {
                        j += 2;
                        while j < b.len() && b[j] != b'{' && b[j] != b';' { j += 1; }
                    }
                    if j < b.len() && b[j] == b'{' && let Some(end) = find_matching_delim(b, j, b'{', b'}') {
                        blank_span(&mut out, i, end);
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    String::from_utf8(out).unwrap()
}

fn slice_has_float_literal(s: &[u8]) -> bool {
    for i in 1..s.len().saturating_sub(1) {
        if s[i] == b'.' && s[i - 1].is_ascii_digit() && s[i + 1].is_ascii_digit() {
            return true;
        }
    }
    false
}

fn slice_has_int_type_hint(s: &[u8]) -> bool {
    const INTS: &[&[u8]] = &[
        b"usize", b"isize", b"u8", b"u16", b"u32", b"u64", b"u128", b"i8", b"i16", b"i32", b"i64", b"i128",
    ];
    INTS.iter().any(|t| {
        s.windows(t.len()).enumerate().any(|(i, w)| {
            w == *t
                && (i == 0 || s[i - 1].is_ascii_digit() || !is_ident_byte(s[i - 1]))
                && (i + t.len() == s.len() || !is_ident_byte(s[i + t.len()]))
        })
    })
}

fn closure_params_have_int_type(step: &str) -> bool {
    let t = step.trim();
    let Some(bar0) = t.find('|') else { return false };
    let rest = &t[bar0 + 1..];
    let Some(bar1) = rest.find('|') else { return false };
    rest[..bar1]
        .split(',')
        .any(|p| p.split_once(':').is_some_and(|(_, ty)| slice_has_int_type_hint(ty.as_bytes())))
}

fn reduce_receiver_is_float(tb: &[u8], dot_reduce_at: usize, inside: &str) -> bool {
    if closure_params_have_int_type(inside) {
        return false;
    }
    if inside.contains(".abs(") || inside.contains("f32") || inside.contains("f64") {
        return true;
    }
    let stmt_start = tb[..dot_reduce_at]
        .iter()
        .rposition(|&c| c == b';' || c == b'{' || c == b'}')
        .map_or(0, |p| p + 1);
    let recv = &tb[stmt_start..dot_reduce_at];
    if contains_word_bytes(recv, b"f32")
        || contains_word_bytes(recv, b"f64")
        || recv.windows(5).any(|w| w == b".abs(")
        || slice_has_float_literal(recv)
    {
        return true;
    }
    if slice_has_int_type_hint(recv) {
        return false;
    }
    // Check if the leading receiver identifier is bound to a float type earlier in the enclosing block.
    let mut k = 0;
    while k < recv.len() && (recv[k].is_ascii_whitespace() || recv[k] == b'&' || recv[k] == b'(') {
        k += 1;
    }
    if recv[k..].starts_with(b"let")
        && k + 3 < recv.len()
        && recv[k + 3].is_ascii_whitespace()
        && let Some(eq) = recv[k..].iter().position(|&c| c == b'=')
    {
        k += eq + 1;
        while k < recv.len() && (recv[k].is_ascii_whitespace() || recv[k] == b'&' || recv[k] == b'(') {
            k += 1;
        }
    }
    let id_start = k;
    while k < recv.len() && is_ident_byte(recv[k]) {
        k += 1;
    }
    let ident = &recv[id_start..k];
    if ident.is_empty() {
        return false;
    }
    let ctx_start = stmt_start.saturating_sub(600);
    let ctx = &tb[ctx_start..stmt_start];
    for line in ctx.split(|&c| c == b';' || c == b'\n') {
        if contains_word_bytes(line, ident)
            && (contains_word_bytes(line, b"f32")
                || contains_word_bytes(line, b"f64")
                || slice_has_float_literal(line))
        {
            return true;
        }
    }
    false
}

fn strip_outer_parens_compact(s: &str) -> String {
    let mut b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    while b.len() >= 2 && b[0] == b'(' && b[b.len() - 1] == b')' {
        let mut depth = 0i32;
        let wraps = b.iter().enumerate().all(|(idx, &ch)| {
            depth += i32::from(ch == b'(') - i32::from(ch == b')');
            !(depth == 0 && idx + 1 < b.len())
        });
        if wraps && depth == 0 { b.pop(); b.remove(0); } else { break; }
    }
    String::from_utf8(b).unwrap_or_default()
}

fn split_top_level_op<'a>(s: &'a str, op: &[u8; 2]) -> Vec<&'a str> {
    let (sb, mut parts, mut start, mut depth, mut i) = (s.as_bytes(), Vec::new(), 0, 0i32, 0);
    while i < sb.len() {
        if matches!(sb[i], b'(' | b'[') { depth += 1; }
        else if matches!(sb[i], b')' | b']') { depth = (depth - 1).max(0); }
        else if depth == 0 && i + 1 < sb.len() && sb[i] == op[0] && sb[i + 1] == op[1] {
            parts.push(s[start..i].trim());
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }
    parts.push(s[start..].trim());
    parts
}

fn find_top_level_gt(s: &str) -> Option<usize> {
    let (sb, mut depth) = (s.as_bytes(), 0i32);
    for i in 0..sb.len() {
        if matches!(sb[i], b'(' | b'[') { depth += 1; }
        else if matches!(sb[i], b')' | b']') { depth = (depth - 1).max(0); }
        else if depth == 0 && sb[i] == b'>' && !matches!(i.checked_sub(1).map(|p| sb[p]), Some(b'-' | b'=')) {
            return Some(i);
        }
    }
    None
}

fn has_safe_nan_guard(cond: &str) -> bool {
    let clauses = split_top_level_op(cond, b"||");
    if clauses.len() < 2 { return false; }
    let compact: Vec<String> = clauses.iter().map(|c| strip_outer_parens_compact(c)).collect();
    let mut saw_cmp = false;
    for cl in &compact {
        let Some(gt) = find_top_level_gt(cl) else { continue };
        saw_cmp = true;
        let ands = split_top_level_op(&cl[..gt], b"&&");
        let lhs = strip_outer_parens_compact(ands.last().copied().unwrap_or(""));
        if lhs.is_empty() || lhs.contains("&&") || lhs.contains("||") { return false; }
        let (w_nan, w_fin, w_finp) = (format!("{lhs}.is_nan()"), format!("!{lhs}.is_finite()"), format!("!({lhs}).is_finite()"));
        if !compact.iter().any(|c| *c == w_nan || *c == w_fin || *c == w_finp) { return false; }
    }
    saw_cmp
}

fn return_is_hw_cap_guarded(outer: &str, rat: usize) -> bool {
    let ob = outer.as_bytes();
    let mut i = rat;
    let mut depth = 0i32;
    while i > 0 {
        i -= 1;
        match ob[i] {
            b'}' => depth += 1,
            b'{' => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    let hdr_start = ob[..i]
                        .iter()
                        .rposition(|&c| c == b';' || c == b'{' || c == b'}')
                        .map_or(0, |p| p + 1);
                    let hdr = &ob[hdr_start..i];
                    return contains_word_bytes(hdr, b"if")
                        && (hdr.windows(6).any(|w| w == b".caps.")
                            || contains_word_bytes(hdr, b"GpuFamily")
                            || contains_word_bytes(hdr, b"simdgroup_bf16"));
                }
            }
            _ => {}
        }
    }
    false
}
fn test_hygiene_violations(sources: &[(String, String)]) -> Vec<String> {
    let mut v = vec![];
    for (r, raw) in sources {
        let (with_strings, code_only) = strip_comments_and_literals(raw);

        for (ln, line) in with_strings.lines().enumerate() {
            for prefix in ["/Users/", "/home/", r"C:\\Users\\", r"C:\Users\", "C:/Users/"] {
                let mut pos = 0;
                while let Some(off) = line[pos..].find(prefix) {
                    let hit = &line[pos + off..];
                    let allowed_synthetic_pii_fixture = (r == "crates/rustymetal/tests/bench_share.rs"
                        || r.ends_with("/bench_share.rs"))
                        && ["/Users/alice/", "/Users/bob/", "/home/alice/", "/home/bob/"]
                            .iter()
                            .any(|d| hit.starts_with(d));
                    if !allowed_synthetic_pii_fixture {
                        v.push(format!(
                            "{r}:{}: hardcoded user home path `{prefix}...` (use env var + #[ignore])",
                            ln + 1
                        ));
                    }
                    pos += off + prefix.len();
                }
            }
        }

        let test_code = mask_to_test_code_only(r, &code_only);
        if test_code.bytes().all(|c| c.is_ascii_whitespace()) { continue; }
        let tb = test_code.as_bytes();

        for method in ["fold", "try_fold", "reduce"] {
            let mut start = 0;
            while let Some(off) = test_code[start..].find(method) {
                let at = start + off;
                let after = at + method.len();
                start = after;
                let prev = tb[..at].iter().copied().rev().find(|c| !c.is_ascii_whitespace());
                let word_ok = (at == 0 || !is_ident_byte(tb[at - 1]))
                    && (after == tb.len() || !is_ident_byte(tb[after]));
                if prev != Some(b'.') || !word_ok { continue; }
                let mut open_p = after;
                while open_p < tb.len() && tb[open_p].is_ascii_whitespace() { open_p += 1; }
                if open_p >= tb.len() || tb[open_p] != b'(' { continue; }
                let Some(close_p) = find_matching_delim(tb, open_p, b'(', b')') else { continue };
                let inside = &test_code[open_p + 1..close_p];
                let compact: String = inside.chars().filter(|c| !c.is_ascii_whitespace()).collect();
                let has_std_fn = ["f32::max", "f64::max", "f32::min", "f64::min"]
                    .iter()
                    .any(|p| compact.contains(p));
                let bad_closure = if method == "reduce" {
                    closure_uses_acc_minmax(inside) && reduce_receiver_is_float(tb, at, inside)
                } else if let Some((init, step)) = split_top_level_comma(inside) {
                    is_float_seed(init) && closure_uses_acc_minmax(step)
                } else {
                    false
                };
                if has_std_fn || bad_closure {
                    v.push(format!(
                        "{r}:{}: NaN-swallowing `.{method}(...)` float reduction (use reference::check::max_abs_diff or max_finite_f32)",
                        line_at(raw, at)
                    ));
                }
            }
        }

        let mut idx = 0;
        while let Some(off) = test_code[idx..].find("if") {
            let at = idx + off;
            idx = at + 2;
            let word_ok = (at == 0 || !is_ident_byte(tb[at - 1]))
                && (at + 2 < tb.len() && (tb[at + 2].is_ascii_whitespace() || tb[at + 2] == b'('));
            if !word_ok {
                continue;
            }
            let mut j = at + 2;
            while j < tb.len() && tb[j] != b'{' && tb[j] != b';' {
                j += 1;
            }
            if j >= tb.len() || tb[j] != b'{' {
                continue;
            }
            let cond = &test_code[at + 2..j];
            let Some(end_b) = find_matching_delim(tb, j, b'{', b'}') else { continue };
            let block = test_code[j + 1..end_b].trim();
            let has_gt = cond.contains('>') && !cond.contains("->") && !cond.contains("=>");
            let looks_float_diff = [".abs(", "max_d", "diff", "ulp", "rel_err", "max_err"]
                .iter()
                .any(|k| cond.contains(k));
            if has_gt && looks_float_diff && !has_safe_nan_guard(cond) && block.starts_with("panic!") {
                v.push(format!(
                    "{r}:{}: `if <diff> > <tol> {{ panic!(...) }}` swallows NaN (use assert!(d <= tol) or reference::check::assert_max_diff_le)",
                    line_at(raw, at)
                ));
            }
        }

        let mut pos = 0;
        while pos < tb.len() {
            if tb[pos] == b'#' && pos + 1 < tb.len() && tb[pos + 1] == b'[' {
                let mut cur = pos;
                let mut has_test = false;
                let mut has_ignore = false;
                while cur < tb.len() {
                    while cur < tb.len() && tb[cur].is_ascii_whitespace() {
                        cur += 1;
                    }
                    if cur + 1 < tb.len() && tb[cur] == b'#' && tb[cur + 1] == b'[' {
                        let Some(end_attr) = find_matching_delim(tb, cur + 1, b'[', b']') else { break };
                        let attr: String = test_code[cur + 2..end_attr]
                            .chars()
                            .filter(|c| !c.is_ascii_whitespace())
                            .collect();
                        if attr == "test" || attr.ends_with("::test") {
                            has_test = true;
                        }
                        if attr == "ignore" || attr.starts_with("ignore=") || attr.starts_with("ignore(") {
                            has_ignore = true;
                        }
                        cur = end_attr + 1;
                    } else {
                        break;
                    }
                }
                while cur < tb.len() && tb[cur].is_ascii_whitespace() {
                    cur += 1;
                }
                if tb[cur..].starts_with(b"pub")
                    && cur + 3 < tb.len()
                    && (tb[cur + 3].is_ascii_whitespace() || tb[cur + 3] == b'(')
                {
                    cur += 3;
                    while cur < tb.len() && tb[cur].is_ascii_whitespace() { cur += 1; }
                    if cur < tb.len() && tb[cur] == b'('
                        && let Some(end_vis) = find_matching_delim(tb, cur, b'(', b')')
                    {
                        cur = end_vis + 1;
                        while cur < tb.len() && tb[cur].is_ascii_whitespace() { cur += 1; }
                    }
                }
                if tb[cur..].starts_with(b"async") && cur + 5 < tb.len() && tb[cur + 5].is_ascii_whitespace() {
                    cur += 5;
                    while cur < tb.len() && tb[cur].is_ascii_whitespace() { cur += 1; }
                }
                if tb[cur..].starts_with(b"fn") && cur + 2 < tb.len() && tb[cur + 2].is_ascii_whitespace() {
                    let fn_pos = cur;
                    while cur < tb.len() && tb[cur] != b'{' && tb[cur] != b';' {
                        cur += 1;
                    }
                    if cur < tb.len()
                        && tb[cur] == b'{'
                        && let Some(end_fn) = find_matching_delim(tb, cur, b'{', b'}')
                    {
                        if has_test && !has_ignore {
                            let outer = blank_nested_fns_and_closures(&test_code[cur + 1..end_fn]);
                            let ob = outer.as_bytes();
                            let mut r_idx = 0;
                            while let Some(roff) = outer[r_idx..].find("return") {
                                let rat = r_idx + roff;
                                r_idx = rat + 6;
                                let wok = (rat == 0 || !is_ident_byte(ob[rat - 1]))
                                    && (rat + 6 == ob.len() || !is_ident_byte(ob[rat + 6]));
                                if !wok || return_is_hw_cap_guarded(&outer, rat) {
                                    continue;
                                }
                                let compact_tail: String = outer[rat + 6..]
                                    .chars()
                                    .filter(|c| !c.is_ascii_whitespace())
                                    .take(7)
                                    .collect();
                                if compact_tail.is_empty()
                                    || compact_tail.starts_with(';')
                                    || compact_tail.starts_with('}')
                                    || compact_tail == "Ok(());"
                                    || compact_tail == "Ok(())}"
                                    || compact_tail == "Ok(())"
                                {
                                    v.push(format!(
                                        "{r}:{}: non-#[ignore] #[test] executes early `return` (add #[ignore = \"...\"] and panic when invoked)",
                                        line_at(raw, cur + 1 + rat)
                                    ));
                                    break;
                                }
                            }
                        }
                        pos = end_fn + 1;
                        continue;
                    }
                    pos = fn_pos + 2;
                    continue;
                }
            }
            pos += 1;
        }
    }
    v
}

#[test]
fn workspace_obeys_test_hygiene_and_path_rules() {
    report(
        test_hygiene_violations(&rust_sources()),
        "tests must not swallow NaNs, silently skip without #[ignore], or hardcode local home paths",
    );
}

#[test]
fn test_hygiene_policy_catches_each_forbidden_form_and_allows_safe_idioms() {
    let forbidden: &[(&str, &str)] = &[
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let d = xs.iter().fold(0.0f32, f32::max); assert!(d < 1e-4); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() {\n let d = xs.iter().fold(\n  0.0_f64,\n  f64::max,\n );\n assert!(d < 1e-6);\n}"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let d = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max); let _ = d; }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let d = xs.iter().fold(0.0, |m, &x| m.max(x)); assert!(d < 1.0); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let d = xs.iter().fold(0.0f32, |m, &x| x.max(m)); assert!(d < 1.0); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let d = xs.iter().copied().reduce(f32::max); let _ = d; }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let xs: Vec<f32> = vec![1.0, 2.0]; let _ = xs.into_iter().reduce(|a, b| a.max(b)); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let _ = [1.0f32, 2.0].into_iter().reduce(|a, b| a.max(b)); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let _ = [f32::NAN, 1.0].into_iter().reduce(|a: f32, b: f32| a.max(b)); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let _ = [1.0f32, f32::NAN].into_iter().reduce(|a, b| a.max(b.powi(2i32))); }"),
        ("crates/reference/src/tq4.rs", "pub fn prod() {}\n#[cfg(test)]\nmod tests {\n #[test] fn u() { let _ = [1.0f32].into_iter().fold(0.0, f32::max); }\n}"),
        ("crates/reference/src/tq4.rs", "pub fn prod() {}\n#[cfg(all(test, target_os = \"macos\"))]\nmod tests {\n #[test] fn u() { let _ = [1.0f32].into_iter().fold(0.0, f32::max); }\n}"),
        ("crates/reference/src/tq4.rs", "pub fn prod() {}\n#[test] fn bare_inline() { let _ = [1.0f32].into_iter().fold(0.0, f32::max); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let max_d = 0.0f32; if max_d > 1e-4 { panic!(\"bad {max_d}\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { if (1.0f32 - 2.0).abs() >= 1e-3 { panic!(\"bad\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let max_d = 0.0f32; if max_d.is_finite() && max_d > 1e-4 { panic!(\"bad\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let (other, max_d) = (0.0f32, 0.0f32); if other.is_nan() || max_d > 1e-4 { panic!(\"bad\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let (check, diff) = (false, f32::NAN); if check && diff.is_nan() || diff > 0.1 { panic!(\"bad diff\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let (other, diff) = (f32::NAN, f32::NAN); if other.is_nan() && diff == 0.0 || diff > 0.1 { panic!(\"bad diff\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let (diff, rel_err) = (0.0f32, f32::NAN); if diff.is_nan() || diff > 0.1 || (rel_err > 0.1) { panic!(\"bad diff\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { if !p.exists() { return; } assert_eq!(1, 1); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let Some(x) = load() else { return }; assert_eq!(x, 1); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { if !p.exists() { return; } let _ = ctx.caps.simdgroup_bf16; }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { if ctx.caps.simdgroup_bf16 { if !fixture.exists() { return; } } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { if miss_a || miss_b { return; } assert_eq!(1, 1); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() -> Result<(), ()> { if miss { return Ok(()); } Ok(()) }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() -> Result<(), ()> { if miss { return Ok(            ()); } Ok(()) }"),
        ("crates/rustymetal/tests/t.rs", "#[test] pub(crate) fn t() { if !p.exists() { return; } assert_eq!(1, 1); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let p = \"/Users/devbox/models/hf/m\"; let _ = p; }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let p = \"C:\\\\Users\\\\devbox\\\\models\"; let _ = p; }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn t() { let p = r\"C:\\Users\\devbox\\models\"; let _ = p; }"),
        ("crates/rustymetal/src/load.rs", "pub fn p() -> &'static str { \"/home/devbox/models/m.gguf\" }"),
    ];
    for (path, code) in forbidden {
        let hits = test_hygiene_violations(&[(path.to_string(), code.to_string())]);
        assert!(!hits.is_empty(), "forbidden form not caught in {path}:\n{code}");
    }

    // Valid non-ASCII Rust identifier in src must not panic and must preserve line numbers.
    let utf8_src = "pub fn naïve() -> usize { 1 }\n#[cfg(test)]\nmod t {\n #[test] fn u() { let _ = [1.0f32].into_iter().fold(0.0, f32::max); }\n}";
    let utf8_hits = test_hygiene_violations(&[("crates/rustymetal/src/u.rs".to_string(), utf8_src.to_string())]);
    assert_eq!(utf8_hits.len(), 1, "expected 1 hit in UTF-8 src, got {utf8_hits:?}");
    assert!(utf8_hits[0].starts_with("crates/rustymetal/src/u.rs:4:"), "wrong line: {:?}", utf8_hits[0]);

    let allowed: &[(&str, &str)] = &[
        ("crates/rustymetal/tests/t.rs", "#[test] fn relu_and_int_fold() { let q = '\"'; let esc = '\\\"'; let _ = (q, esc); let r: Vec<f32> = [-1.0f32, 2.0].into_iter().map(|x| x.max(0.0)).collect(); let m = [1usize, 3].into_iter().fold(0usize, |a, b| a.max(b)); let m2 = [1usize, 3].into_iter().reduce(|a, b| a.max(b)); let m3 = [1usize, 3].into_iter().reduce(|a: usize, b: usize| a.max(b)); assert_eq!(r[0], 0.0); assert_eq!((m, m2, m3), (3, Some(3), Some(3))); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn safe_nan_guard_ok() { let (a, b, max_d) = (0.0f32, 0.0f32, 0.0f32); if !max_d.is_finite() || max_d > 1e-4 { panic!(\"bad\"); } if (max_d.is_nan()) || max_d > 1e-4 { panic!(\"bad\"); } if !(a - b).abs().is_finite() || (a - b).abs() > 1e-4 { panic!(\"bad\"); } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] #[ignore = \"needs local weights\"] fn local_only() { if !p.exists() { return; } }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn closure_return_ok() { let cb = || { return; }; cb(); let cb2 = move |x: i32| { if x == 0 { return; } }; cb2(0); assert_eq!(2 + 2, 4); }"),
        ("crates/rustymetal/tests/t.rs", "#[test] fn hw_cap_skip_ok() { if !ctx.caps.simdgroup_bf16 { return; } assert_eq!(1, 1); }"),
        ("crates/rustymetal/tests/bench_share.rs", "#[test] fn scrubs_pii() { let sample = \"/Users/alice/models/foo.gguf\"; assert!(!sample.is_empty()); }"),
        ("crates/rustymetal/src/prod.rs", "// Comment mentioning /Users/someone and .fold(0.0, f32::max)\npub fn ok(xs: &[f32]) -> usize { let naïve = xs.len(); naïve }"),
    ];
    for (path, code) in allowed {
        let hits = test_hygiene_violations(&[(path.to_string(), code.to_string())]);
        assert!(hits.is_empty(), "false positive in {path}: {hits:?}\ncode:\n{code}");
    }
}
