//! Semantic code analyzers built on `scanner`:
//! - JSON lookup/accessor key extraction (`extract_json_lookup_keys`) for `--models-config` parity
//! - `#[cfg(test)] mod <name>;` external test-module graph resolution (`find_cfg_test_files`)

use super::scanner::{decode_string_literal, is_ident_byte, skip_char_literal, skip_literal, strip_comments};
use std::collections::BTreeSet;

fn prev_non_ws(b: &[u8], mut idx: usize) -> Option<usize> {
    while idx > 0 {
        idx -= 1;
        if !b[idx].is_ascii_whitespace() {
            return Some(idx);
        }
    }
    None
}

fn next_non_ws(b: &[u8], mut idx: usize) -> Option<usize> {
    while idx < b.len() {
        if !b[idx].is_ascii_whitespace() {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn is_get_or_helper_call(code: &str, lit_start: usize, lit_end: usize) -> bool {
    let b = code.as_bytes();
    let Some(after) = next_non_ws(b, lit_end) else { return false };
    let after_ok = b[after] == b')'
        || (b[after] == b',' && next_non_ws(b, after + 1).is_some_and(|q| b[q] == b')'));
    if !after_ok {
        return false;
    }
    let Some(before) = prev_non_ws(b, lit_start) else { return false };
    if b[before] == b'(' {
        // Check `.get("key")`
        let Some(id_end) = prev_non_ws(b, before) else { return false };
        if !is_ident_byte(b[id_end]) {
            return false;
        }
        let mut id_start = id_end + 1;
        while id_start > 0 && is_ident_byte(b[id_start - 1]) {
            id_start -= 1;
        }
        let ident = &code[id_start..=id_end];
        let dot = prev_non_ws(b, id_start).is_some_and(|p| b[p] == b'.');
        return ident == "get" && dot;
    }
    if b[before] == b',' {
        // Check `opt_*(expr, "key")` or `req_*(expr, "key")`
        let mut p = before;
        while p > 0 {
            p -= 1;
            match b[p] {
                b'(' => {
                    let Some(id_end) = prev_non_ws(b, p) else { return false };
                    if !is_ident_byte(b[id_end]) {
                        return false;
                    }
                    let mut id_start = id_end + 1;
                    while id_start > 0 && is_ident_byte(b[id_start - 1]) {
                        id_start -= 1;
                    }
                    let ident = &code[id_start..=id_end];
                    return ident.starts_with("opt_") || ident.starts_with("req_");
                }
                b';' | b'{' | b'}' | b')' | b',' | b'"' => return false,
                _ => {}
            }
        }
    }
    false
}

fn is_match_arm_key(code: &str, lit_start: usize, lit_end: usize) -> bool {
    let b = code.as_bytes();
    let Some(before) = prev_non_ws(b, lit_start) else { return false };
    if !matches!(b[before], b'{' | b'}' | b',' | b'|') {
        return false;
    }
    let mut k = lit_end;
    loop {
        let Some(p) = next_non_ws(b, k) else { return false };
        if p + 1 < b.len() && b[p] == b'=' && b[p + 1] == b'>' {
            return true;
        }
        if b[p] == b'|' {
            let Some(next_lit) = next_non_ws(b, p + 1) else { return false };
            if let Some((_, end)) = decode_string_literal(code, next_lit) {
                k = end;
                continue;
            }
        }
        return false;
    }
}

/// Extract JSON keys actually read in a function body via `.get("k")`, `opt_*(obj, "k")`,
/// `req_*(obj, "k")`, or (when `allow_match_arms`) match-arm patterns `"k" =>`.
/// Rejects diagnostic-only `format!(...)` / error string mentions.
pub(crate) fn extract_json_lookup_keys(body: &str, allow_match_arms: bool) -> BTreeSet<String> {
    let b = body.as_bytes();
    let mut keys = BTreeSet::new();
    let mut i = 0;
    while i < b.len() {
        if let Some(next) = skip_char_literal(b, i) {
            i = next;
        } else if let Some((decoded, next)) = decode_string_literal(body, i) {
            if is_get_or_helper_call(body, i, next)
                || (allow_match_arms && is_match_arm_key(body, i, next))
            {
                keys.insert(decoded);
            }
            i = next;
        } else {
            i += 1;
        }
    }
    keys
}

fn join_norm(dir: &str, rel_part: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in dir.split('/').chain(rel_part.split('/')) {
        match seg {
            "" | "." => {}
            ".." => { parts.pop(); }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn resolve_mod_target(
    parent_path: &str,
    mod_name: &str,
    attr_path: Option<&str>,
    all_paths: &BTreeSet<&str>,
) -> Option<String> {
    let (parent_dir, file_name) = match parent_path.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", parent_path),
    };
    let stem = file_name.strip_suffix(".rs").unwrap_or(file_name);
    let mut cands = Vec::new();
    if let Some(rp) = attr_path {
        cands.push(join_norm(parent_dir, rp));
        cands.push(join_norm(&join_norm(parent_dir, stem), rp));
    } else {
        let is_dir_root = matches!(file_name, "mod.rs" | "lib.rs" | "main.rs")
            || parent_dir.ends_with("/src/bin")
            || parent_dir.ends_with("/examples");
        if is_dir_root {
            cands.push(join_norm(parent_dir, &format!("{mod_name}.rs")));
            cands.push(join_norm(parent_dir, &format!("{mod_name}/mod.rs")));
        } else {
            let sub = join_norm(parent_dir, stem);
            cands.push(join_norm(&sub, &format!("{mod_name}.rs")));
            cands.push(join_norm(&sub, &format!("{mod_name}/mod.rs")));
        }
    }
    cands.into_iter().find(|c| all_paths.contains(c.as_str()))
}

struct ModDecl {
    name: String,
    attr_path: Option<String>,
    cfg_test: bool,
}

fn scan_external_mod_decls(raw: &str) -> Vec<ModDecl> {
    let stripped = strip_comments(raw);
    let (b, n) = (stripped.as_bytes(), stripped.len());
    let mut decls = Vec::new();
    let (mut i, mut brace_depth) = (0usize, 0i32);
    let mut cfg_test_depth: Option<i32> = None;
    let mut pending_cfg_test = false;
    let mut pending_path: Option<String> = None;

    while i < n {
        if let Some(next) = skip_literal(b, i) {
            i = next;
            continue;
        }
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Outer attribute `#[...]` (skip inner `#![...]`)
        if b[i] == b'#' && i + 1 < n && b[i + 1] == b'[' {
            let attr_start = i + 2;
            let (mut j, mut depth) = (attr_start, 1i32);
            while j < n && depth > 0 {
                if let Some(next) = skip_literal(b, j) {
                    j = next;
                    continue;
                }
                depth += i32::from(b[j] == b'[') - i32::from(b[j] == b']');
                j += 1;
            }
            let inner = &stripped[attr_start..j.saturating_sub(1)];
            let compact: String = inner.chars().filter(|c| !c.is_whitespace()).collect();
            if compact == "cfg(test)" {
                pending_cfg_test = true;
            } else if let Some(rest) = inner.trim().strip_prefix("path")
                && let Some(eq_rest) = rest.trim_start().strip_prefix('=')
            {
                let rhs = eq_rest.trim_start();
                if !rhs.is_empty()
                    && let Some((decoded, _)) = decode_string_literal(rhs, 0)
                {
                    pending_path = Some(decoded);
                }
            }
            i = j;
            continue;
        }
        if b[i] == b'{' {
            brace_depth += 1;
            if pending_cfg_test && cfg_test_depth.is_none() {
                cfg_test_depth = Some(brace_depth);
            }
            pending_cfg_test = false;
            pending_path = None;
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            if cfg_test_depth == Some(brace_depth) {
                cfg_test_depth = None;
            }
            brace_depth = (brace_depth - 1).max(0);
            pending_cfg_test = false;
            pending_path = None;
            i += 1;
            continue;
        }
        if is_ident_byte(b[i]) {
            let start = i;
            while i < n && is_ident_byte(b[i]) {
                i += 1;
            }
            let word = &stripped[start..i];
            if word == "pub" {
                let mut j = i;
                while j < n && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < n && b[j] == b'(' {
                    let mut d = 1i32;
                    j += 1;
                    while j < n && d > 0 {
                        d += i32::from(b[j] == b'(') - i32::from(b[j] == b')');
                        j += 1;
                    }
                    i = j;
                }
                continue;
            }
            if word == "mod" {
                let mut j = i;
                while j < n && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                let name_start = j;
                while j < n && is_ident_byte(b[j]) {
                    j += 1;
                }
                let name = &stripped[name_start..j];
                let mut k = j;
                while k < n && b[k].is_ascii_whitespace() {
                    k += 1;
                }
                if !name.is_empty() && k < n && b[k] == b';' {
                    decls.push(ModDecl {
                        name: name.to_string(),
                        attr_path: pending_path.take(),
                        cfg_test: pending_cfg_test || cfg_test_depth.is_some(),
                    });
                    pending_cfg_test = false;
                    i = k + 1;
                    continue;
                }
                // Inline `mod foo { ... }`: preserve `pending_cfg_test` for the `{`!
                i = j;
                continue;
            }
            // Any other keyword/item clears pending attributes unless it starts a `{` block.
            if !matches!(word, "unsafe" | "async" | "const" | "extern" | "default") {
                pending_path = None;
                if matches!(word, "use" | "type" | "static") {
                    pending_cfg_test = false;
                }
            }
            continue;
        }
        if b[i] == b';' {
            pending_cfg_test = false;
            pending_path = None;
        }
        i += 1;
    }
    decls
}

/// Resolve external unit-test files that are ONLY declared under `#[cfg(test)] mod <name>;`
/// (or transitively from such a test-only module), never by bare basename.
pub(crate) fn find_cfg_test_files(sources: &[(String, String)]) -> BTreeSet<String> {
    let all_paths: BTreeSet<&str> = sources.iter().map(|(p, _)| p.as_str()).collect();
    let mut cfg_edges: Vec<(&str, String)> = Vec::new();
    let mut prod_edges: Vec<(&str, String)> = Vec::new();

    for (path, raw) in sources {
        for d in scan_external_mod_decls(raw) {
            if let Some(target) = resolve_mod_target(path, &d.name, d.attr_path.as_deref(), &all_paths) {
                if d.cfg_test {
                    cfg_edges.push((path.as_str(), target));
                } else {
                    prod_edges.push((path.as_str(), target));
                }
            }
        }
    }

    let mut test_only: BTreeSet<String> = BTreeSet::new();
    loop {
        let mut changed = false;
        let is_prod_included = |target: &str, cur: &BTreeSet<String>| {
            prod_edges.iter().any(|(src, dst)| dst == target && !cur.contains(*src))
        };
        for (_, dst) in &cfg_edges {
            if !test_only.contains(dst) && !is_prod_included(dst, &test_only) {
                test_only.insert(dst.clone());
                changed = true;
            }
        }
        for (src, dst) in &prod_edges {
            if test_only.contains(*src) && !test_only.contains(dst) && !is_prod_included(dst, &test_only) {
                test_only.insert(dst.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    test_only
}
