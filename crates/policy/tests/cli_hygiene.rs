#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Mechanical CLI hygiene policy checks (`std`-only, `< 0.5 s`):
//! 1. Every parsed long `--flag` across the 10 primary CLI commands appears in its `HELP` text
//!    (with a shrinking allowlist that fails on stale entries).
//! 2. Every parsed long `--flag` in `examples/serve/main.rs` is accounted for in `src/serve/config.rs`
//!    (`MODELS_CONFIG_CLI_FLAGS`, `models_config_field`, or shrinking allowlist), and every
//!    `models_config_field` JSON key exists in `apply_model_fields` or `serve/sampling/io.rs`.
//! 3. Duplication & parallel-knob ratchets for offload flags, `--wsp-patch` / `--allow-routed-experts`,
//!    and a hard ban on `"--lowrank-edit"` in `crates/rustymetal/{src,examples}/`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            if !p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                rs_files(&p, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

fn report(violations: Vec<String>, rule: &str) {
    assert!(violations.is_empty(), "{rule}:\n  {}", violations.join("\n  "));
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_flag_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// If `b[i]` starts a normal `"..."` or raw `r#"..."#` Rust string literal, return the end index.
fn skip_string_literal(b: &[u8], i: usize) -> Option<usize> {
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
    if b[i] == b'r'
        && i + 1 < n
        && (b[i + 1] == b'"' || b[i + 1] == b'#')
        && !(i > 0 && is_ident_byte(b[i - 1]) && b[i - 1] != b'b' && b[i - 1] != b'c')
    {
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
                    && b[j + 1..=j + hashes].iter().all(|&c| c == b'#')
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

/// Strip `//` and nested `/* ... */` comments while preserving string literals and UTF-8 bytes.
fn strip_comments(text: &str) -> String {
    let b = text.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if let Some(next) = skip_string_literal(b, i) {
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

/// Remove comments and ONLY the specific item/block annotated with `#[cfg(test)]`, resuming
/// cleanly on subsequent production code (e.g. `#[cfg(test)] mod tests;` before `parse_args`).
fn non_test_code(text: &str) -> String {
    let stripped = strip_comments(text);
    let b = stripped.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if let Some(next) = skip_string_literal(b, i) {
            out.extend_from_slice(&b[i..next]);
            i = next;
        } else if b[i..].starts_with(b"#[cfg(test)]") {
            i += b"#[cfg(test)]".len();
            let (mut attr_brackets, mut brace_depth, mut in_braces) = (0i32, 0i32, false);
            while i < n {
                if let Some(next) = skip_string_literal(b, i) {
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
                b'n' => { out.push(b'\n'); i += 2; }
                b'r' => { out.push(b'\r'); i += 2; }
                b't' => { out.push(b'\t'); i += 2; }
                other => { out.push(other); i += 2; }
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

/// Locate `const <NAME> ... ;` items in comment-stripped code; return `(name, start, end)`.
fn find_const_items(code: &str) -> Vec<(String, usize, usize)> {
    let (b, n) = (code.as_bytes(), code.len());
    let mut items = Vec::new();
    let mut i = 0;
    while i < n {
        if let Some(next) = skip_string_literal(b, i) {
            i = next;
            continue;
        }
        let at_const = b[i..].starts_with(b"const")
            && (i == 0 || !is_ident_byte(b[i - 1]))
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
            if !name.is_empty() && name != "fn" {
                let mut k = j;
                while k < n {
                    if let Some(next) = skip_string_literal(b, k) {
                        k = next;
                        continue;
                    }
                    if b[k] == b';' {
                        items.push((name.to_string(), start, k + 1));
                        i = k + 1;
                        break;
                    }
                    k += 1;
                }
                if k < n {
                    continue;
                }
            }
        }
        i += 1;
    }
    items
}

fn extract_help_text(code: &str) -> String {
    let mut combined = String::new();
    for (name, start, end) in find_const_items(code) {
        if !name.contains("HELP") {
            continue;
        }
        let slice = &code[start..end];
        let b = slice.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'"' && let Some(next) = skip_string_literal(b, i) {
                combined.push_str(&unescape_rust_string(&slice[i + 1..next - 1]));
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

/// Extract standalone `"--[a-z][a-z0-9-]*=?"` literals outside `const *HELP*/*USAGE*/*LIST*`.
fn extract_parsed_long_flags(code: &str) -> BTreeSet<String> {
    let skip: Vec<(usize, usize)> = find_const_items(code)
        .into_iter()
        .filter(|(name, _, _)| {
            name.contains("HELP") || name.contains("USAGE") || name.contains("LIST")
        })
        .map(|(_, s, e)| (s, e))
        .collect();
    let mut flags = BTreeSet::new();
    let (b, n) = (code.as_bytes(), code.len());
    let mut i = 0;
    while i < n {
        if let Some((_, end)) = skip.iter().find(|&&(s, e)| i >= s && i < e) {
            i = *end;
            continue;
        }
        if b[i] == b'"' && let Some(next) = skip_string_literal(b, i) {
            if let Some(flag) = normalize_standalone_long_flag(&code[i + 1..next - 1]) {
                flags.insert(flag.to_string());
            }
            i = next;
        } else if let Some(next) = skip_string_literal(b, i) {
            i = next;
        } else {
            i += 1;
        }
    }
    flags
}

fn contains_flag_token(hay: &str, needle: &str) -> bool {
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

fn help_documents_flag(help: &str, flag: &str) -> bool {
    if contains_flag_token(help, flag) {
        return true;
    }
    if let Some(stem) = flag.strip_prefix("--no-").or_else(|| flag.strip_prefix("--")) {
        return contains_flag_token(help, &format!("--[no-]{stem}"));
    }
    false
}

fn check_command_help(cmd: &str, codes: &[&str], help: &str, allowlist: &[&str]) -> Vec<String> {
    let mut parsed = BTreeSet::new();
    for text in codes {
        parsed.extend(extract_parsed_long_flags(&non_test_code(text)));
    }
    let allow: BTreeSet<&str> = allowlist.iter().copied().collect();
    let mut v = Vec::new();
    for flag in &parsed {
        if !help_documents_flag(help, flag) && !allow.contains(flag.as_str()) {
            v.push(format!("{cmd}: parsed flag {flag} missing from HELP"));
        }
    }
    for &entry in allowlist {
        if !parsed.contains(entry) {
            v.push(format!("{cmd}: stale allowlist entry {entry} (no longer parsed)"));
        } else if help_documents_flag(help, entry) {
            v.push(format!("{cmd}: stale allowlist entry {entry} (now documented in HELP)"));
        }
    }
    v
}

fn extract_fn_body<'a>(code: &'a str, fn_name: &str) -> &'a str {
    let pat = format!("fn {fn_name}");
    let start = code.find(&pat).unwrap_or_else(|| panic!("missing `{pat}`"));
    let b = code.as_bytes();
    let mut i = start + pat.len();
    while i < b.len() && b[i] != b'{' {
        i = skip_string_literal(b, i).unwrap_or(i + 1);
    }
    let open = i;
    let mut depth = 0i32;
    while i < b.len() {
        if let Some(next) = skip_string_literal(b, i) {
            i = next;
            continue;
        }
        depth += i32::from(b[i] == b'{') - i32::from(b[i] == b'}');
        if depth == 0 {
            return &code[open..=i];
        }
        i += 1;
    }
    panic!("unclosed body for `{pat}`");
}

/// Split `s` on commas outside string literals so single-line or multi-line match arms both work.
fn split_outside_quotes(s: &str, sep: u8) -> Vec<&str> {
    let b = s.as_bytes();
    let (mut out, mut start, mut i) = (Vec::new(), 0usize, 0usize);
    while i < b.len() {
        if let Some(next) = skip_string_literal(b, i) {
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

fn check_serve_config_parity(
    serve_main_text: &str,
    config_rs_text: &str,
    sampling_io_text: &str,
    no_models_config_allowlist: &[&str],
) -> Vec<String> {
    let serve_code = non_test_code(serve_main_text);
    let config_code = non_test_code(config_rs_text);
    let sampling_code = non_test_code(sampling_io_text);

    let (_, s, e) = find_const_items(&config_code)
        .into_iter()
        .find(|(name, _, _)| name == "MODELS_CONFIG_CLI_FLAGS")
        .expect("MODELS_CONFIG_CLI_FLAGS not found");
    let cli_flags = extract_parsed_long_flags(&config_code[s..e]);

    let mcf_body = extract_fn_body(&config_code, "models_config_field");
    let (mut mapped_flags, mut field_keys) = (BTreeSet::new(), BTreeSet::new());
    for arm in split_outside_quotes(mcf_body, b',') {
        let Some((lhs, rhs)) = arm.split_once("=>") else { continue };
        let lhs_flags = extract_parsed_long_flags(lhs);
        if lhs_flags.is_empty() {
            continue;
        }
        mapped_flags.extend(lhs_flags);
        if let Some(q1) = rhs.find('"') && let Some(q2) = rhs[q1 + 1..].find('"') {
            field_keys.insert(rhs[q1 + 1..q1 + 1 + q2].to_string());
        }
    }

    let mut serve_flags = extract_parsed_long_flags(&serve_code);
    serve_flags.remove("--help");
    let allow: BTreeSet<&str> = no_models_config_allowlist.iter().copied().collect();
    let mut v = Vec::new();
    for flag in &serve_flags {
        if !cli_flags.contains(flag) && !mapped_flags.contains(flag) && !allow.contains(flag.as_str()) {
            v.push(format!("serve/main.rs: {flag} missing from MODELS_CONFIG_CLI_FLAGS / models_config_field"));
        }
    }
    for &entry in no_models_config_allowlist {
        if !serve_flags.contains(entry) {
            v.push(format!("SERVE_NO_MODELS_CONFIG_ALLOWLIST: stale {entry} (not parsed in serve/main.rs)"));
        } else if cli_flags.contains(entry) || mapped_flags.contains(entry) {
            v.push(format!("SERVE_NO_MODELS_CONFIG_ALLOWLIST: stale {entry} (now mapped in serve/config.rs)"));
        }
    }

    let apply_body = extract_fn_body(&config_code, "apply_model_fields");
    let router_body = extract_fn_body(&config_code, "parse_router_config_json");
    let sampling_body = extract_fn_body(&sampling_code, "apply_models_config_sampling_defaults");
    for key in &field_keys {
        let found = if let Some(sub) = key.strip_prefix("models[].") {
            router_body.contains(&format!("\"{sub}\""))
        } else if let Some(sub) = key.strip_prefix("sampling_defaults.") {
            sampling_body.contains(&format!("\"{sub}\""))
        } else {
            apply_body.contains(&format!("\"{key}\""))
        };
        if !found {
            v.push(format!("serve/config.rs: models_config_field key \"{key}\" unhandled in apply_model_fields / sampling_defaults"));
        }
    }
    v
}

fn check_duplication_and_parallel_knobs(
    sources: &[(String, String)],
    offload_allowed: &[&str],
    wsp_patch_allowed: &[&str],
) -> Vec<String> {
    const OFFLOAD_FLAGS: &[&str] = &["--offload", "--mem-budget", "--mem-budget-mib", "--moe-cache-mib", "--pin-moe-layers"];
    const WSP_PATCH_FLAGS: &[&str] = &["--wsp-patch", "--allow-routed-experts"];

    let offload_allow: BTreeSet<&str> = offload_allowed.iter().copied().collect();
    let wsp_allow: BTreeSet<&str> = wsp_patch_allowed.iter().copied().collect();
    let (mut offload_hits, mut wsp_hits, mut v) = (BTreeSet::new(), BTreeSet::new(), Vec::new());

    for (path, raw) in sources {
        if path.ends_with("/tests.rs") || path.ends_with("/region_tests.rs") {
            continue;
        }
        let code = non_test_code(raw);
        if code.contains("--lowrank-edit") {
            v.push(format!("{path}: forbidden \"--lowrank-edit\" (extend --wsp-patch instead)"));
        }
        let flags = extract_parsed_long_flags(&code);
        let hit_offload: Vec<&str> = OFFLOAD_FLAGS.iter().copied().filter(|f| flags.contains(*f)).collect();
        if !hit_offload.is_empty() {
            offload_hits.insert(path.as_str());
            if !offload_allow.contains(path.as_str()) {
                v.push(format!("{path}: raw offload flag(s) {hit_offload:?} outside src/offload/cli.rs"));
            }
        }
        let hit_wsp: Vec<&str> = WSP_PATCH_FLAGS.iter().copied().filter(|f| flags.contains(*f)).collect();
        if !hit_wsp.is_empty() {
            wsp_hits.insert(path.as_str());
            if !wsp_allow.contains(path.as_str()) {
                v.push(format!("{path}: raw WSP patch flag(s) {hit_wsp:?} outside ratcheted files"));
            }
        }
    }
    for &entry in offload_allowed {
        if !offload_hits.contains(entry) {
            v.push(format!("OFFLOAD_RATCHET: stale entry {entry}"));
        }
    }
    for &entry in wsp_patch_allowed {
        if !wsp_hits.contains(entry) {
            v.push(format!("WSP_PATCH_RATCHET: stale entry {entry}"));
        }
    }
    v
}

fn read_rel(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[test]
fn cli_help_documents_every_parsed_long_flag() {
    let offload_cli = read_rel("crates/rustymetal/src/offload/cli.rs");
    let serve_main = read_rel("crates/rustymetal/examples/serve/main.rs");
    let serve_cli = read_rel("crates/rustymetal/examples/serve/cli.rs");
    let gen_cli = read_rel("crates/rustymetal/examples/generate/cli.rs");
    let gen_main = read_rel("crates/rustymetal/examples/generate/main.rs");
    let lora_train = read_rel("crates/rustymetal/examples/lora_train.rs");
    let dpo_train = read_rel("crates/rustymetal/examples/dpo_train.rs");
    let wsp_help_src = read_rel("crates/rustymetal/examples/wsp/help.rs");
    let wsp_mods: Vec<String> = [
        "main.rs", "build_cov.rs", "unlearn.rs", "probe_depth.rs",
        "implant.rs", "apply_edits.rs", "export.rs", "verify_quant.rs",
    ]
    .iter()
    .map(|f| read_rel(&format!("crates/rustymetal/examples/wsp/{f}")))
    .collect();
    let wsp_discover = read_rel("crates/rustymetal/examples/wsp_discover.rs");
    let wsp_cache = read_rel("crates/rustymetal/examples/wsp_cache_prelude.rs");
    let daemon_src = read_rel("crates/rustymetal/src/bin/cli/daemon.rs");
    let launch_src = read_rel("crates/rustymetal/src/bin/cli/launch.rs");
    let tune_src = read_rel("crates/rustymetal/src/bin/cli/tune/mod.rs");

    let wsp_refs: Vec<&str> = wsp_mods.iter().map(String::as_str).collect();
    let specs: &[(&str, &[&str], String, &[&str])] = &[
        ("serve", &[&serve_main, &offload_cli], extract_help_text(&non_test_code(&serve_cli)),
         &["--draft", "--draft-n", "--draft-n-min", "--spec-draft-n-min", "--spec-draft-p-min"]),
        ("generate", &[&gen_cli, &gen_main, &offload_cli], extract_help_text(&non_test_code(&gen_cli)), &[]),
        ("lora-train", &[&lora_train], extract_help_text(&non_test_code(&lora_train)), &[]),
        ("dpo-train", &[&dpo_train], extract_help_text(&non_test_code(&dpo_train)), &[]),
        ("wsp", &wsp_refs, extract_help_text(&non_test_code(&wsp_help_src)),
         &["--no-span-only", "--ple", "--offload"]),
        ("wsp-discover", &[&wsp_discover], extract_help_text(&non_test_code(&wsp_discover)), &[]),
        ("wsp-cache-prelude", &[&wsp_cache], extract_help_text(&non_test_code(&wsp_cache)), &[]),
        ("daemon", &[&daemon_src], extract_help_text(&non_test_code(&daemon_src)), &["--models-config"]),
        ("launch", &[&launch_src], extract_help_text(&non_test_code(&launch_src)), &[]),
        ("tune", &[&tune_src], extract_help_text(&non_test_code(&tune_src)), &[]),
    ];

    let mut v = Vec::new();
    for (cmd, codes, help, allow) in specs {
        assert!(!help.trim().is_empty(), "{cmd}: failed to extract HELP text");
        v.extend(check_command_help(cmd, codes, help, allow));
    }
    if !contains_flag_token(&extract_help_text(&non_test_code(&launch_src)), "-p") {
        v.push("launch: parsed short flag -p missing from LAUNCH_HELP".into());
    }
    report(v, "CLI HELP flag coverage");
}

#[test]
fn serve_flags_stay_in_sync_with_models_config() {
    const SERVE_NO_MODELS_CONFIG_ALLOWLIST: &[&str] = &[
        "--cache-disk", "--cache-disk-max-size", "--cache-disk-min-tokens", "--context-shift",
        "--control-vector", "--control-vector-layer-range", "--control-vector-scaled", "--draft",
        "--draft-k", "--draft-max", "--draft-min", "--draft-n",
        "--draft-n-min", "--draft-p-min", "--keep", "--lora-init-without-apply",
        "--low-mem", "--no-context-shift", "--no-spec-ngram", "--offload",
        "--slot-save-path", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
        "--spec-ngram", "--spec-ngram-draft-max", "--spec-ngram-n-max", "--spec-ngram-n-min",
    ];
    let v = check_serve_config_parity(
        &read_rel("crates/rustymetal/examples/serve/main.rs"),
        &read_rel("crates/rustymetal/src/serve/config.rs"),
        &read_rel("crates/rustymetal/src/serve/sampling/io.rs"),
        SERVE_NO_MODELS_CONFIG_ALLOWLIST,
    );
    report(v, "serve CLI <-> models-config parity");
}

#[test]
fn cli_flag_duplication_and_parallel_knob_ratchets() {
    const OFFLOAD_RATCHET: &[&str] = &[
        "crates/rustymetal/src/offload/cli.rs",
        "crates/rustymetal/examples/eval_ppl/main.rs",
        "crates/rustymetal/examples/serve/main.rs",
        "crates/rustymetal/examples/serve/encoder.rs",
        "crates/rustymetal/examples/wsp/unlearn.rs",
        "crates/rustymetal/examples/wsp/probe_depth.rs",
        "crates/rustymetal/examples/wsp/implant.rs",
    ];
    const WSP_PATCH_RATCHET: &[&str] = &[
        "crates/rustymetal/src/serve/config.rs",
        "crates/rustymetal/examples/serve/main.rs",
        "crates/rustymetal/examples/generate/cli.rs",
        "crates/rustymetal/examples/lora_train.rs",
        "crates/rustymetal/examples/wsp/main.rs",
        "crates/rustymetal/examples/wsp/apply_edits.rs",
        "crates/rustymetal/examples/wsp/probe_depth.rs",
    ];
    let mut paths = Vec::new();
    rs_files(&root().join("crates/rustymetal/src"), &mut paths);
    rs_files(&root().join("crates/rustymetal/examples"), &mut paths);
    let mut by_rel = BTreeMap::new();
    for p in paths {
        by_rel.insert(rel(&p), fs::read_to_string(&p).unwrap());
    }
    let sources: Vec<(String, String)> = by_rel.into_iter().collect();
    report(
        check_duplication_and_parallel_knobs(&sources, OFFLOAD_RATCHET, WSP_PATCH_RATCHET),
        "CLI flag duplication & parallel-knob ratchet",
    );
}

#[test]
fn cli_hygiene_catches_each_forbidden_form() {
    let help = "options:\n  --draft-model PATH\n  --ple-damp F\n  --[no-]context-shift\n";
    let code = r#"fn parse(a: &str) { match a { "--missing" | "--draft" | "--ple" | "--context-shift" | "--no-context-shift" => {} _ => {} } }"#;
    let v = check_command_help("demo", &[code], help, &[]);
    assert!(v.iter().any(|m| m.contains("--missing")), "{v:?}");
    assert!(v.iter().any(|m| m.contains("--draft")), "prefix match must not hide --draft: {v:?}");
    assert!(v.iter().any(|m| m.contains("--ple")), "prefix match must not hide --ple: {v:?}");
    assert!(!v.iter().any(|m| m.contains("context-shift")), "--[no-] must cover both: {v:?}");

    let v_stale = check_command_help("demo", &[code], help, &["--ghost", "--context-shift"]);
    assert!(v_stale.iter().any(|m| m.contains("stale allowlist entry --ghost")), "{v_stale:?}");
    assert!(v_stale.iter().any(|m| m.contains("stale allowlist entry --context-shift")), "{v_stale:?}");

    let fake_serve = r#"fn run_cli(a: &str) { match a { "--host" | "--unmapped-knob" => {} _ => {} } }"#;
    let fake_cfg = r#"
        const MODELS_CONFIG_CLI_FLAGS: &[&str] = &["--host"];
        fn models_config_field(f: &str) -> Option<&'static str> {
            Some(match f { "--dead" => "dead_field", "--temp" => "sampling_defaults.dead_temp", _ => return None })
        }
        fn parse_router_config_json() { let _ = "path"; }
        fn apply_model_fields() { let _ = "slots"; }
    "#;
    let fake_samp = r#"fn apply_models_config_sampling_defaults() { let _ = "temperature"; }"#;
    let v_cfg = check_serve_config_parity(fake_serve, fake_cfg, fake_samp, &["--stale-knob"]);
    assert!(v_cfg.iter().any(|m| m.contains("--unmapped-knob")), "{v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("dead_field")), "{v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("sampling_defaults.dead_temp")), "{v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("--stale-knob")), "{v_cfg:?}");

    let synth_sources = vec![
        ("crates/rustymetal/examples/rogue_offload.rs".into(), r#"fn f(a: &str) { if a == "--offload" {} }"#.into()),
        ("crates/rustymetal/examples/rogue_wsp.rs".into(), r#"fn f(a: &str) { if a == "--wsp-patch" {} }"#.into()),
        ("crates/rustymetal/examples/rogue_lowrank.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/wsp/comment_only.rs".into(), "// never add --lowrank-edit\nfn f() {}".into()),
    ];
    let v_dup = check_duplication_and_parallel_knobs(&synth_sources, &[], &[]);
    assert!(v_dup.iter().any(|m| m.contains("rogue_offload.rs")), "{v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("rogue_wsp.rs")), "{v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("rogue_lowrank.rs")), "{v_dup:?}");
    assert!(!v_dup.iter().any(|m| m.contains("comment_only.rs")), "{v_dup:?}");

    let utf8_and_pretest = "\
        //! CLI — λ-guard …\n\
        #[cfg(test)]\n\
        mod tests;\n\
        const HELP: &str = \"usage: — --ok\";\n\
        pub fn parse(a: &str) { match a { \"--ok\" | \"--after-pretest\" => {} _ => {} } }\n\
        #[cfg(test)]\n\
        mod inline_tests { const X: &str = \"--only-in-test\"; }\n";
    let extracted_help = extract_help_text(&non_test_code(utf8_and_pretest));
    let v_utf8 = check_command_help("utf8", &[utf8_and_pretest], &extracted_help, &[]);
    assert!(v_utf8.iter().any(|m| m.contains("--after-pretest")), "{v_utf8:?}");
    assert!(!v_utf8.iter().any(|m| m.contains("--ok")), "{v_utf8:?}");
    assert!(!v_utf8.iter().any(|m| m.contains("--only-in-test")), "{v_utf8:?}");
}
