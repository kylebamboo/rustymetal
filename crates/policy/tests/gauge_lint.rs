#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Gauge & architecture-gate source policy checks (`std`-only, zero GPU):
//! 1. Exhaustive `LlamaModel` specialized architecture field disposition across all 7 subsystem gates.
//! 2. Bidirectional lockstep between `Arch::Llama` entries in `gguf/config.rs::ARCH_NAMES` and
//!    the `let permuted = ...` RoPE un-permutation set in `lora/gguf.rs::load_gguf`.
//! 3. T0 host libm ban (`f64::exp`, `f64::ln`, `f32::exp`, `f32::ln`, `.exp()`, `.ln()`) in
//!    non-test production Rust under `src/wsp/`, `src/abliterate/`, and `src/abliterate.rs`.
//! 4. No `pre_mlp_states_at(` residual direction mining in `examples/wsp/`, and bounded
//!    `--norm-preserving` (relative floor + `NORM_PRESERVE_MAX_RATIO` cap) in `abliterate` & `wsp`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Tightly-pinned allowlist of non-arch `pub <field>: Option<...>` fields on `LlamaModel`.
/// Every other `pub <field>: Option<...>` field is treated as a specialized architecture and must
/// appear as an explicit `.field` access in all 7 subsystem gates.
const NON_ARCH_OPTION_FIELDS: &[&str] = &[
    "lm_head",
    "adapter",
    "steer",
    "media",
    "sampling_arch",
    "max_position_embeddings",
    "pooling_type",
];

const ARCH_GATES: &[(&str, &str)] = &[
    ("crates/rustymetal/src/wsp/mutate.rs", "fn check_wsp_supported"),
    ("crates/rustymetal/src/imatrix/collect.rs", "fn validate_model"),
    ("crates/rustymetal/src/prune/width_ridge_pass.rs", "fn run_width_ridge_layers"),
    ("crates/rustymetal/src/steer/tap.rs", "fn check_tappable"),
    ("crates/rustymetal/src/lora/active.rs", "fn check_adapters_supported"),
    ("crates/rustymetal/src/kvcache/shift.rs", "fn context_shift_unsupported"),
    ("crates/rustymetal/src/abliterate/project.rs", "fn check_excise_supported"),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            if !p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                files(&p, ext, out);
            }
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    i
}

fn scan_raw_str(bytes: &[u8], i: usize) -> Option<usize> {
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

fn scan_quoted_str(bytes: &[u8], i: usize) -> Option<usize> {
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

fn scan_char_lit(bytes: &[u8], i: usize) -> Option<usize> {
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

fn scan_literal(bytes: &[u8], i: usize) -> Option<usize> {
    scan_raw_str(bytes, i).or_else(|| scan_quoted_str(bytes, i)).or_else(|| scan_char_lit(bytes, i))
}

/// Find the closing delimiter matching `bytes[open_idx] == open` (skipping string/char literals).
fn find_balanced(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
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

fn strip_comments(text: &str) -> String {
    strip_lex(text, false)
}

fn strip_comments_and_strings(text: &str) -> String {
    strip_lex(text, true)
}

/// Remove `#[cfg(test)]`-annotated items (preserving `\n` for exact 1-based line numbers).
fn strip_cfg_test_items(code: &str) -> String {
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
                        if bytes[i] == b'#' && bytes.get(skip_ws(bytes, i + 1)) == Some(&b'[')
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
fn extract_brace_block(code_no_comments: &str, anchor: &str) -> Result<String, String> {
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

fn contains_ident(code: &str, ident: &str) -> bool {
    let (bytes, ib) = (code.as_bytes(), ident.as_bytes());
    (0..=bytes.len().saturating_sub(ib.len())).any(|i| {
        bytes[i..].starts_with(ib)
            && (i == 0 || !is_ident(bytes[i - 1]))
            && bytes.get(i + ib.len()).is_none_or(|&b| !is_ident(b))
    })
}

fn contains_field_access(code: &str, field: &str) -> bool {
    let (bytes, fb) = (code.as_bytes(), field.as_bytes());
    (0..bytes.len()).any(|i| {
        bytes[i] == b'.'
            && (i == 0 || bytes[i - 1] != b'.')
            && bytes.get(i + 1) != Some(&b'.')
            && {
                let j = skip_ws(bytes, i + 1);
                bytes[j..].starts_with(fb) && bytes.get(j + fb.len()).is_none_or(|&b| !is_ident(b))
            }
    })
}

fn contains_call(code: &str, name: &str) -> bool {
    let (bytes, nb) = (code.as_bytes(), name.as_bytes());
    (0..=bytes.len().saturating_sub(nb.len())).any(|i| {
        bytes[i..].starts_with(nb)
            && (i == 0 || !is_ident(bytes[i - 1]))
            && bytes.get(skip_ws(bytes, i + nb.len())) == Some(&b'(')
    })
}

fn contains_method_call(code: &str, name: &str) -> bool {
    let (bytes, nb) = (code.as_bytes(), name.as_bytes());
    (0..bytes.len()).any(|i| {
        bytes[i] == b'.'
            && (i == 0 || bytes[i - 1] != b'.')
            && bytes.get(i + 1) != Some(&b'.')
            && {
                let j = skip_ws(bytes, i + 1);
                bytes[j..].starts_with(nb) && bytes.get(skip_ws(bytes, j + nb.len())) == Some(&b'(')
            }
    })
}

fn extract_llama_model_arch_fields(model_rs: &str) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
    let body = extract_brace_block(&strip_comments_and_strings(model_rs), "pub struct LlamaModel")?;
    let inner = body.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).unwrap_or("");
    let (mut entries, mut start, mut depth) = (Vec::new(), 0usize, 0usize);
    for (idx, b) in inner.bytes().enumerate() {
        match b {
            b'<' | b'(' | b'[' | b'{' => depth += 1,
            b'>' | b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                entries.push(&inner[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < inner.len() {
        entries.push(&inner[start..]);
    }
    let mut all_pub_options = BTreeSet::new();
    for raw in entries {
        let mut s = raw.trim();
        while s.starts_with("#[") {
            let Some(close) = s.find(']') else { break };
            s = s[close + 1..].trim_start();
        }
        let Some(rest) = s.strip_prefix("pub").filter(|r| r.starts_with(char::is_whitespace)) else {
            continue;
        };
        let rest = rest.trim_start();
        let ident_end = rest.bytes().take_while(|&b| is_ident(b)).count();
        if ident_end == 0 || !(rest.as_bytes()[0].is_ascii_alphabetic() || rest.as_bytes()[0] == b'_') {
            continue;
        }
        let Some(ty) = rest[ident_end..].trim_start().strip_prefix(':') else { continue };
        let ty = ty.trim_start();
        let is_opt = ty
            .strip_prefix("Option")
            .or_else(|| ty.strip_prefix("std::option::Option"))
            .or_else(|| ty.strip_prefix("core::option::Option"))
            .is_some_and(|t| t.trim_start().starts_with('<'));
        if is_opt {
            all_pub_options.insert(rest[..ident_end].to_string());
        }
    }
    let allow: BTreeSet<&str> = NON_ARCH_OPTION_FIELDS.iter().copied().collect();
    let arch: BTreeSet<String> = all_pub_options.iter().filter(|f| !allow.contains(f.as_str())).cloned().collect();
    if arch.is_empty() {
        return Err("extracted 0 arch fields from `pub struct LlamaModel`".into());
    }
    Ok((arch, all_pub_options))
}

fn check_arch_gate(gate_path: &str, fn_sig: &str, source: &str, arch_fields: &BTreeSet<String>) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(source), fn_sig)
        .map_err(|e| format!("{gate_path} (`{fn_sig}`): {e}"))?;
    let missing: Vec<String> =
        arch_fields.iter().filter(|f| !contains_field_access(&body, f)).map(|f| format!(".{f}")).collect();
    if !missing.is_empty() {
        return Err(format!("{gate_path} (`{fn_sig}`): missing explicit LlamaModel arch field disposition for: {}", missing.join(", ")));
    }
    Ok(())
}

fn extract_string_literals(code: &str) -> Vec<String> {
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

fn extract_gguf_arch_llama_names(config_rs: &str) -> Result<BTreeSet<String>, String> {
    let code = strip_comments(config_rs);
    let start = code.find("const ARCH_NAMES").ok_or("gguf/config.rs: missing `const ARCH_NAMES`")?;
    let eq = code[start..].find('=').map(|o| start + o + 1).ok_or("gguf/config.rs: missing `=`")?;
    let open = code[eq..].find('[').map(|o| eq + o).ok_or("gguf/config.rs: missing `[`")?;
    let close = find_balanced(code.as_bytes(), open, b'[', b']').ok_or("gguf/config.rs: unclosed `[`")?;
    let (arr, mut out, mut k) = (&code[open + 1..close], BTreeSet::new(), 0usize);
    let ab = arr.as_bytes();
    while k < ab.len() {
        if let Some(end) = scan_literal(ab, k) {
            k = end;
        } else if ab[k] == b'(' {
            let t_close = find_balanced(ab, k, b'(', b')').ok_or("gguf/config.rs: unclosed `(`")?;
            let tuple = &arr[k + 1..t_close];
            if let Some(comma) = tuple.rfind(',')
                && tuple[comma + 1..].trim() == "Arch::Llama"
                && let Some(name) = extract_string_literals(&tuple[..comma]).into_iter().next()
            {
                out.insert(name);
            }
            k = t_close + 1;
        } else {
            k += 1;
        }
    }
    if out.is_empty() {
        return Err("gguf/config.rs: found 0 `Arch::Llama` entries in `const ARCH_NAMES`".into());
    }
    Ok(out)
}

fn extract_lora_permuted_arches(lora_gguf_rs: &str) -> Result<BTreeSet<String>, String> {
    let body = extract_brace_block(&strip_comments(lora_gguf_rs), "fn load_gguf")
        .map_err(|e| format!("crates/rustymetal/src/lora/gguf.rs (`fn load_gguf`): {e}"))?;
    let start = body.find("let permuted").ok_or("lora/gguf.rs (`fn load_gguf`): missing `let permuted`")?;
    let bytes = body.as_bytes();
    let mut i = start + "let permuted".len();
    while i < bytes.len() {
        if let Some(end) = scan_literal(bytes, i) {
            i = end;
            continue;
        }
        if bytes[i] == b';' {
            let out: BTreeSet<String> = extract_string_literals(&body[start..i])
                .into_iter()
                .filter(|s| s != "general.architecture")
                .collect();
            return if out.is_empty() { Err("lora/gguf.rs (`let permuted`): extracted 0 arches".into()) } else { Ok(out) };
        }
        i += 1;
    }
    Err("lora/gguf.rs: unterminated `let permuted`".into())
}

fn check_lora_rope_lockstep(config_rs: &str, lora_gguf_rs: &str) -> Result<(), String> {
    let gguf_llama = extract_gguf_arch_llama_names(config_rs)?;
    if !gguf_llama.contains("llama") {
        return Err("gguf/config.rs: `Arch::Llama` set must contain \"llama\"".into());
    }
    let lora_perm = extract_lora_permuted_arches(lora_gguf_rs)?;
    if lora_perm != gguf_llama {
        let missing: Vec<_> = gguf_llama.difference(&lora_perm).collect();
        let extra: Vec<_> = lora_perm.difference(&gguf_llama).collect();
        return Err(format!(
            "GGUF LoRA RoPE permutation drift: gguf/config.rs `Arch::Llama` = {gguf_llama:?} vs \
             lora/gguf.rs `let permuted` = {lora_perm:?} (missing: {missing:?}, extra: {extra:?})"
        ));
    }
    Ok(())
}

/// Find forbidden host libm `exp`/`ln` calls across non-test production Rust (multiline-aware).
fn find_libm_violations(rel_path: &str, source: &str) -> Vec<String> {
    let prod = strip_cfg_test_items(&strip_comments_and_strings(source));
    let (bytes, mut hits, mut ln) = (prod.as_bytes(), Vec::new(), 1usize);
    for i in 0..bytes.len() {
        if bytes[i] == b'\n' {
            ln += 1;
            continue;
        }
        for ty in ["f64", "f32"] {
            let tb = ty.as_bytes();
            if bytes[i..].starts_with(tb) && (i == 0 || !is_ident(bytes[i - 1])) {
                let j = skip_ws(bytes, i + tb.len());
                if bytes[j..].starts_with(b"::") {
                    let k = skip_ws(bytes, j + 2);
                    for f in ["exp", "ln"] {
                        let fb = f.as_bytes();
                        if bytes[k..].starts_with(fb) && bytes.get(k + fb.len()).is_none_or(|&c| !is_ident(c)) {
                            hits.push(format!("{rel_path}:{ln}: forbidden host libm `{ty}::{f}` (use `reference::rope::{f}_f64`)"));
                        }
                    }
                }
            }
        }
        if bytes[i] == b'.' && (i == 0 || bytes[i - 1] != b'.') && bytes.get(i + 1) != Some(&b'.') {
            let j = skip_ws(bytes, i + 1);
            for f in ["exp", "ln"] {
                let fb = f.as_bytes();
                if bytes[j..].starts_with(fb) && bytes.get(skip_ws(bytes, j + fb.len())) == Some(&b'(') {
                    hits.push(format!("{rel_path}:{ln}: forbidden host libm `.{f}()` (use `reference::rope::{f}_f64`)"));
                }
            }
        }
    }
    hits
}

fn check_examples_direction_mining(sources: &[(&str, &str)]) -> Result<(), String> {
    let (mut hidden_calls, mut bad) = (0usize, Vec::new());
    for &(path, src) in sources {
        let prod = strip_cfg_test_items(&strip_comments_and_strings(src));
        if contains_call(&prod, "hidden_states_at") {
            hidden_calls += 1;
        }
        let (bytes, needle, mut ln) = (prod.as_bytes(), b"pre_mlp_states_at", 1usize);
        for i in 0..bytes.len() {
            if bytes[i] == b'\n' {
                ln += 1;
            } else if bytes[i..].starts_with(needle)
                && (i == 0 || !is_ident(bytes[i - 1]))
                && bytes.get(skip_ws(bytes, i + needle.len())) == Some(&b'(')
            {
                bad.push(format!("{path}:{ln}: forbidden `pre_mlp_states_at(` in examples/wsp (use `hidden_states_at`)"));
            }
        }
    }
    if hidden_calls == 0 {
        return Err("crates/rustymetal/examples/wsp/: expected >= 1 `hidden_states_at(` call".into());
    }
    if !bad.is_empty() {
        return Err(bad.join("\n"));
    }
    Ok(())
}

fn check_rescale_norms_bounded(path: &str, project_rs: &str) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(project_rs), "fn rescale_norms")
        .map_err(|e| format!("{path} (`fn rescale_norms`): {e}"))?;
    let mut missing = Vec::new();
    if !contains_ident(&body, "NORM_PRESERVE_REL_FLOOR") || !contains_ident(&body, "norm_orig") {
        missing.push("relative norm floor (`NORM_PRESERVE_REL_FLOOR` with `norm_orig`)");
    }
    if !contains_ident(&body, "NORM_PRESERVE_MAX_RATIO") {
        missing.push("max-ratio cap (`NORM_PRESERVE_MAX_RATIO`)");
    }
    if !(body.contains("BinaryOp::Min")
        || contains_method_call(&body, "try_minimum")
        || contains_method_call(&body, "min"))
    {
        missing.push("min/clamp op (`BinaryOp::Min`, `.try_minimum(`, or `.min(`)");
    }
    if !missing.is_empty() {
        return Err(format!("{path} (`fn rescale_norms`): missing {}", missing.join("; ")));
    }
    Ok(())
}

fn check_compute_projected_col_bounded(path: &str, ops_rs: &str) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(ops_rs), "fn compute_projected_col")
        .map_err(|e| format!("{path} (`fn compute_projected_col`): {e}"))?;
    let mut missing = Vec::new();
    if !contains_ident(&body, "collinearity_floor") || !contains_ident(&body, "n_old") {
        missing.push("relative norm floor (`collinearity_floor` with `n_old`)");
    }
    if !contains_ident(&body, "NORM_PRESERVE_MAX_RATIO") || !contains_method_call(&body, "min") {
        missing.push("max-ratio cap (`NORM_PRESERVE_MAX_RATIO` with `.min(`)");
    }
    if !missing.is_empty() {
        return Err(format!("{path} (`fn compute_projected_col`): missing {}", missing.join("; ")));
    }
    Ok(())
}

#[test]
fn llama_model_arch_gates_are_exhaustive() {
    let r = root();
    let model_src = fs::read_to_string(r.join("crates/rustymetal/src/nn/model.rs")).unwrap();
    let (arch_fields, all_pub_options) = extract_llama_model_arch_fields(&model_src).unwrap();
    for &non_arch in NON_ARCH_OPTION_FIELDS {
        assert!(all_pub_options.contains(non_arch), "stale NON_ARCH_OPTION_FIELDS entry `{non_arch}`");
    }
    assert!(
        arch_fields.len() >= 10
            && arch_fields.contains("gemma4")
            && arch_fields.contains("deepseek2")
            && arch_fields.contains("nemochonk"),
        "unexpected LlamaModel arch field set ({}): {arch_fields:?}",
        arch_fields.len()
    );
    let failures: Vec<String> = ARCH_GATES
        .iter()
        .filter_map(|&(p, sig)| check_arch_gate(p, sig, &fs::read_to_string(r.join(p)).unwrap(), &arch_fields).err())
        .collect();
    assert!(failures.is_empty(), "incomplete LlamaModel arch gates:\n{}", failures.join("\n"));
}

#[test]
fn gguf_lora_rope_permuted_matches_arch_llama() {
    let r = root();
    let cfg = fs::read_to_string(r.join("crates/rustymetal/src/gguf/config.rs")).unwrap();
    let lora = fs::read_to_string(r.join("crates/rustymetal/src/lora/gguf.rs")).unwrap();
    check_lora_rope_lockstep(&cfg, &lora).unwrap();
}

#[test]
fn t0_libm_ban_in_wsp_and_abliterate() {
    let r = root();
    let mut paths = Vec::new();
    files(&r.join("crates/rustymetal/src/wsp"), "rs", &mut paths);
    files(&r.join("crates/rustymetal/src/abliterate"), "rs", &mut paths);
    paths.push(r.join("crates/rustymetal/src/abliterate.rs"));
    paths.sort();
    let (mut scanned, mut hits) = (0usize, Vec::new());
    for p in paths {
        if !p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs") {
            scanned += 1;
            hits.extend(find_libm_violations(&rel(&p), &fs::read_to_string(&p).unwrap()));
        }
    }
    assert!(scanned >= 5, "sanity check: scanned only {scanned} files");
    assert!(hits.is_empty(), "T0 libm ban violated:\n{}", hits.join("\n"));
}

#[test]
fn wsp_examples_direction_mining_and_bounded_norm_preserve() {
    let r = root();
    let mut ex_paths = Vec::new();
    files(&r.join("crates/rustymetal/examples/wsp"), "rs", &mut ex_paths);
    ex_paths.sort();
    let owned: Vec<(String, String)> = ex_paths
        .into_iter()
        .filter(|p| !p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs"))
        .map(|p| (rel(&p), fs::read_to_string(&p).unwrap()))
        .collect();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(p, s)| (p.as_str(), s.as_str())).collect();
    check_examples_direction_mining(&refs).unwrap();

    let proj = "crates/rustymetal/src/abliterate/project.rs";
    check_rescale_norms_bounded(proj, &fs::read_to_string(r.join(proj)).unwrap()).unwrap();
    let ops = "crates/rustymetal/src/wsp/ops.rs";
    check_compute_projected_col_bounded(ops, &fs::read_to_string(r.join(ops)).unwrap()).unwrap();
}

#[test]
fn self_test_check1_rejects_missing_arch_field_and_comment_or_string_escapes() {
    let mock_model = r#"
        pub struct LlamaModel {
            pub lm_head: Option<Linear>,
            pub max_position_embeddings: Option<usize>,
            pub(crate) source_dir: Option<PathBuf>,
            pub gemma4: Option<Box<Gemma4Extra>>,
            pub deepseek2: Option<Box<DeepSeek2Extra>>,
            pub nemochonk: Option<Box<NemoChonkExtra>>,
        }
    "#;
    let (fields, _) = extract_llama_model_arch_fields(mock_model).unwrap();
    assert_eq!(fields, BTreeSet::from(["deepseek2".into(), "gemma4".into(), "nemochonk".into()]));

    let bad_gate = r#"
        fn mock_gate(model: &LlamaModel) -> Result<()> {
            // model.nemochonk in comment; "model.nemochonk" in string; prefix collision
            let _msg = "model.nemochonk";
            let _prefix = &model.nemochonk_other;
            if model.gemma4.is_some() || model.deepseek2.is_some() { return Err(e); }
            Ok(())
        }
    "#;
    let err = check_arch_gate("mock/gate.rs", "fn mock_gate", bad_gate, &fields).unwrap_err();
    assert!(err.contains("mock/gate.rs") && err.contains("fn mock_gate") && err.contains(".nemochonk"), "{err}");

    let ok_gate = "fn mock_gate(model: &LlamaModel) { let _s = (&model.gemma4, &model.deepseek2, &model.nemochonk); }";
    check_arch_gate("mock/gate.rs", "fn mock_gate", ok_gate, &fields).unwrap();
}

#[test]
fn self_test_check2_rejects_mismatched_arch_llama_and_permuted_sets() {
    let cfg = r#"const ARCH_NAMES: [(&str, Arch); 4] = [("llama", Arch::Llama), ("mistral3", Arch::Llama), ("ministral3", Arch::Llama), ("qwen3", Arch::Qwen3)];"#;
    let missing = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3")); } }"#;
    let extra = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3" | "ministral3" | "ghost_arch")); } }"#;
    let ok = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3" | "ministral3")); } }"#;
    assert!(check_lora_rope_lockstep(cfg, missing).unwrap_err().contains("ministral3"));
    assert!(check_lora_rope_lockstep(cfg, extra).unwrap_err().contains("ghost_arch"));
    check_lora_rope_lockstep(cfg, ok).unwrap();
}

#[test]
fn self_test_check3_rejects_libm_and_ignores_comments_strings_and_cfg_test() {
    let clean = r##"
        // x.exp() and f64::ln(y)
        /* nested /* f32::exp(z) */ y.ln() */
        fn ok(x: f64, a: &Array) {
            let _ = ("x.exp() f64::ln(y) .ln()", r#"x.ln() f32::ln(z)"#);
            let _ = reference::rope::exp_f64(x) + reference::rope::ln_f64(x);
            let _ = (a.try_exp(), a.try_ln());
        }
        #[cfg(test)]
        mod tests { fn t() { let _ = 1.0_f64.exp() + f64::ln(2.0); } }
    "##;
    assert!(find_libm_violations("mock.rs", clean).is_empty());
    for bad in [
        "fn f(x: f64) -> f64 { x.exp() }",
        "fn f(x: f64) -> f64 { x.\nexp() }",
        "fn f(x: f64) -> f64 { x.ln() }",
        "fn f(x: f64) -> f64 { f64::exp(x) }",
        "fn f(x: f64) -> f64 { f64::ln(x) }",
        "fn f(x: f32) -> f32 { f32::exp(x) }",
        "fn f(x: f32) -> f32 { f32::ln(x) }",
    ] {
        assert!(!find_libm_violations("mock.rs", bad).is_empty(), "expected hit for `{bad}`");
    }
}

#[test]
fn self_test_check4_rejects_pre_mlp_mining_and_unbounded_norm_preserve() {
    let ok_ex = "fn run() { /* pre_mlp_states_at( */ let _ = \"pre_mlp_states_at(\"; let _ = model.hidden_states_at(&t, &[0]); }";
    check_examples_direction_mining(&[("examples/wsp/ok.rs", ok_ex)]).unwrap();

    let bad_ex = "fn run() { let _ = model.hidden_states_at(&t, &[0]); let _ = model.pre_mlp_states_at(&t, &[0]); }";
    let err = check_examples_direction_mining(&[("examples/wsp/bad.rs", bad_ex)]).unwrap_err();
    assert!(err.contains("examples/wsp/bad.rs") && err.contains("pre_mlp_states_at"), "{err}");

    let no_floor = "fn rescale_norms() { let m = NORM_PRESERVE_MAX_RATIO; let _ = norm_orig.try_minimum(&m); }";
    let no_cap = "fn rescale_norms() { let f = NORM_PRESERVE_REL_FLOOR; let _ = norm_orig.try_minimum(&f); }";
    let no_min = "fn rescale_norms() { let _ = (NORM_PRESERVE_REL_FLOOR, NORM_PRESERVE_MAX_RATIO, norm_orig); }";
    assert!(check_rescale_norms_bounded("project.rs", no_floor).is_err());
    assert!(check_rescale_norms_bounded("project.rs", no_cap).is_err());
    assert!(check_rescale_norms_bounded("project.rs", no_min).is_err());

    let p_no_cap = "fn compute_projected_col() { if n_new >= mul(collinearity_floor, n_old) { let _ = div(n_old, n_new); } }";
    let p_no_floor = "fn compute_projected_col() { let _ = div(n_old, n_new).min(NORM_PRESERVE_MAX_RATIO); }";
    assert!(check_compute_projected_col_bounded("ops.rs", p_no_cap).is_err());
    assert!(check_compute_projected_col_bounded("ops.rs", p_no_floor).is_err());
}
