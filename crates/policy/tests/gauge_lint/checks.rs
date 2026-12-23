//! Implementation of Checks 1–4 for `gauge_lint`.

use std::collections::BTreeSet;

use crate::NON_ARCH_OPTION_FIELDS;
use crate::lex::{
    bare_ident, contains_call, contains_field_access, extract_brace_block, extract_string_literals,
    find_balanced, is_ident, parse_rust_ident, scan_literal, skip_ws, split_top_level_commas,
    strip_cfg_test_items, strip_comments, strip_comments_and_strings, tokenize_code,
};

/// Check 1a: extract all `pub <field>: Option<...>` fields (including raw identifiers like `r#gen`)
/// from `pub struct LlamaModel`, failing closed on unparsed `pub` fields.
pub(crate) fn extract_llama_model_arch_fields(
    model_rs: &str,
) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
    let body = extract_brace_block(&strip_comments_and_strings(model_rs), "pub struct LlamaModel")?;
    let inner = body.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).unwrap_or("");
    let mut all_pub_options = BTreeSet::new();
    for raw in split_top_level_commas(inner) {
        let mut s = raw.trim();
        while s.starts_with('#') {
            let b = s.as_bytes();
            let b_open = skip_ws(b, 1);
            let Some(close) = find_balanced(b, b_open, b'[', b']') else {
                return Err(format!("unclosed attribute on `LlamaModel` field: `{s}`"));
            };
            s = s[close + 1..].trim_start();
        }
        let Some(rest) = s.strip_prefix("pub").filter(|r| r.starts_with(char::is_whitespace)) else {
            continue;
        };
        let rest = rest.trim_start();
        // Skip restricted visibility written with a space, e.g. `pub (crate) field: ...`.
        if rest.starts_with('(') {
            continue;
        }
        let Some((ident, after_ident)) = parse_rust_ident(rest) else {
            return Err(format!("unparsed `pub` field identifier in `pub struct LlamaModel`: `{s}`"));
        };
        let Some(ty) = after_ident.trim_start().strip_prefix(':') else {
            return Err(format!("unparsed `pub` field missing `:` in `pub struct LlamaModel`: `{s}`"));
        };
        let ty = ty.trim_start();
        let ty_clean = ty.strip_prefix("::").map_or(ty, str::trim_start);
        let is_opt = ty_clean
            .strip_prefix("Option")
            .or_else(|| ty_clean.strip_prefix("std::option::Option"))
            .or_else(|| ty_clean.strip_prefix("core::option::Option"))
            .is_some_and(|t| t.trim_start().starts_with('<'));
        if is_opt {
            all_pub_options.insert(ident.to_string());
        }
    }
    let allow: BTreeSet<&str> = NON_ARCH_OPTION_FIELDS.iter().copied().collect();
    let arch: BTreeSet<String> =
        all_pub_options.iter().filter(|f| !allow.contains(bare_ident(f))).cloned().collect();
    if arch.is_empty() {
        return Err("extracted 0 arch fields from `pub struct LlamaModel`".into());
    }
    Ok((arch, all_pub_options))
}

/// Check 1b: verify a subsystem gate references every specialized `LlamaModel` arch field.
pub(crate) fn check_arch_gate(
    gate_path: &str,
    fn_sig: &str,
    source: &str,
    arch_fields: &BTreeSet<String>,
) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(source), fn_sig)
        .map_err(|e| format!("{gate_path} (`{fn_sig}`): {e}"))?;
    let missing: Vec<String> =
        arch_fields.iter().filter(|f| !contains_field_access(&body, f)).map(|f| format!(".{f}")).collect();
    if !missing.is_empty() {
        return Err(format!(
            "{gate_path} (`{fn_sig}`): missing explicit LlamaModel arch field disposition for: {}",
            missing.join(", ")
        ));
    }
    Ok(())
}

/// Check 2a: extract every `Arch::Llama` name from `gguf/config.rs::ARCH_NAMES`
/// (tolerating optional trailing tuple commas and whitespace).
pub(crate) fn extract_gguf_arch_llama_names(config_rs: &str) -> Result<BTreeSet<String>, String> {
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
            let parts = split_top_level_commas(tuple);
            if parts.len() != 2 {
                return Err(format!("gguf/config.rs: unexpected tuple shape in `ARCH_NAMES`: `({tuple})`"));
            }
            let arch_variant: String = parts[1].chars().filter(|c| !c.is_whitespace()).collect();
            if arch_variant == "Arch::Llama" {
                let name = extract_string_literals(parts[0])
                    .into_iter()
                    .next()
                    .ok_or_else(|| format!("gguf/config.rs: missing string literal in `({tuple})`"))?;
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

/// Check 2b: extract the `let permuted = ...;` architecture set in `lora/gguf.rs::load_gguf`.
pub(crate) fn extract_lora_permuted_arches(lora_gguf_rs: &str) -> Result<BTreeSet<String>, String> {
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
            return if out.is_empty() {
                Err("lora/gguf.rs (`let permuted`): extracted 0 arches".into())
            } else {
                Ok(out)
            };
        }
        i += 1;
    }
    Err("lora/gguf.rs: unterminated `let permuted`".into())
}

pub(crate) fn check_lora_rope_lockstep(config_rs: &str, lora_gguf_rs: &str) -> Result<(), String> {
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

/// Match angle-qualified primitive paths `<f64>::ln`, `<f32>::exp`, `<core::primitive::f64>::ln`, etc.
fn match_angle_qualified_libm(prod: &str, i: usize) -> Option<(&'static str, &'static str)> {
    let bytes = prod.as_bytes();
    if bytes.get(i) != Some(&b'<') {
        return None;
    }
    // Exclude turbofish generics like `SomeType::<f64>::ln`.
    let mut prev = i;
    while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
        prev -= 1;
    }
    if prev >= 2 && &bytes[prev - 2..prev] == b"::" {
        return None;
    }
    let mut p = skip_ws(bytes, i + 1);
    if bytes[p..].starts_with(b"::") {
        p = skip_ws(bytes, p + 2);
    }
    loop {
        let (seg, _) = parse_rust_ident(&prod[p..])?;
        let after = skip_ws(bytes, p + seg.len());
        if bytes[after..].starts_with(b"::") {
            p = skip_ws(bytes, after + 2);
            continue;
        }
        let ty = match seg {
            "f64" => "f64",
            "f32" => "f32",
            _ => return None,
        };
        if bytes.get(after) != Some(&b'>') {
            return None;
        }
        let colons = skip_ws(bytes, after + 1);
        if !bytes[colons..].starts_with(b"::") {
            return None;
        }
        let k = skip_ws(bytes, colons + 2);
        for f in ["exp", "ln"] {
            let fb = f.as_bytes();
            if bytes[k..].starts_with(fb) && bytes.get(k + fb.len()).is_none_or(|&c| !is_ident(c)) {
                return Some((ty, f));
            }
        }
        return None;
    }
}

/// Check 3: find forbidden host libm `exp`/`ln` calls across non-test production Rust (multiline-aware).
pub(crate) fn find_libm_violations(rel_path: &str, source: &str) -> Vec<String> {
    let prod = strip_cfg_test_items(&strip_comments_and_strings(source));
    let (bytes, mut hits, mut ln) = (prod.as_bytes(), Vec::new(), 1usize);
    for i in 0..bytes.len() {
        if bytes[i] == b'\n' {
            ln += 1;
            continue;
        }
        if let Some((ty, f)) = match_angle_qualified_libm(&prod, i) {
            hits.push(format!(
                "{rel_path}:{ln}: forbidden host libm `<{ty}>::{f}` (use `reference::rope::{f}_f64`)"
            ));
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
                            hits.push(format!(
                                "{rel_path}:{ln}: forbidden host libm `{ty}::{f}` (use `reference::rope::{f}_f64`)"
                            ));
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
                    hits.push(format!(
                        "{rel_path}:{ln}: forbidden host libm `.{f}()` (use `reference::rope::{f}_f64`)"
                    ));
                }
            }
        }
    }
    hits
}

/// Check 4a: `examples/wsp/` mines residual-stream `hidden_states_at(` and never `pre_mlp_states_at(`.
pub(crate) fn check_examples_direction_mining(sources: &[(&str, &str)]) -> Result<(), String> {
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
                bad.push(format!(
                    "{path}:{ln}: forbidden `pre_mlp_states_at(` in examples/wsp (use `hidden_states_at`)"
                ));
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

/// Collect `target` plus single-hop local `let [mut] <var> ... = <rhs>;` aliases referencing `target`.
fn direct_let_aliases(tokens: &[String], target: &str) -> BTreeSet<String> {
    let mut aliases = BTreeSet::from([target.to_string()]);
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == "let" {
            let mut j = i + 1;
            if tokens.get(j).is_some_and(|t| t == "mut") {
                j += 1;
            }
            if let Some(var) = tokens.get(j)
                && var != "_"
                && parse_rust_ident(var).is_some_and(|(id, rest)| id == var && rest.is_empty())
            {
                let mut k = j + 1;
                let mut depth = 0usize;
                let mut eq_idx = None;
                while k < tokens.len() {
                    match tokens[k].as_str() {
                        "(" | "[" | "{" | "<" => depth += 1,
                        ")" | "]" | "}" | ">" => depth = depth.saturating_sub(1),
                        "=" if depth == 0 => {
                            eq_idx = Some(k);
                            break;
                        }
                        ";" if depth == 0 => break,
                        _ => {}
                    }
                    k += 1;
                }
                if let Some(eq) = eq_idx {
                    let (mut m, mut d) = (eq + 1, 0usize);
                    while m < tokens.len() {
                        match tokens[m].as_str() {
                            "(" | "[" | "{" => d += 1,
                            ")" | "]" | "}" => d = d.saturating_sub(1),
                            ";" if d == 0 => break,
                            _ => {}
                        }
                        m += 1;
                    }
                    if tokens[eq + 1..m].iter().any(|t| t == target) {
                        aliases.insert(var.clone());
                    }
                }
            }
        }
        i += 1;
    }
    aliases
}

fn find_matching_token_paren(tokens: &[String], open_idx: usize) -> Option<usize> {
    if tokens.get(open_idx).map(String::as_str) != Some("(") {
        return None;
    }
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate().skip(open_idx) {
        if tok == "(" {
            depth += 1;
        } else if tok == ")" {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

fn split_token_args(tokens: &[String]) -> Vec<&[String]> {
    let (mut out, mut start, mut depth) = (Vec::new(), 0usize, 0usize);
    for (idx, tok) in tokens.iter().enumerate() {
        match tok.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth = depth.saturating_sub(1),
            "," if depth == 0 => {
                out.push(&tokens[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        out.push(&tokens[start..]);
    }
    out
}

fn unwrap_single_ident(mut arg: &[String]) -> Option<&str> {
    loop {
        if arg.first().map(String::as_str) == Some("&") {
            arg = &arg[1..];
            if arg.first().map(String::as_str) == Some("mut") {
                arg = &arg[1..];
            }
            continue;
        }
        if arg.len() >= 2
            && arg.first().map(String::as_str) == Some("(")
            && arg.last().map(String::as_str) == Some(")")
            && find_matching_token_paren(arg, 0) == Some(arg.len() - 1)
        {
            arg = &arg[1..arg.len() - 1];
            continue;
        }
        break;
    }
    (arg.len() == 1).then(|| arg[0].as_str())
}

fn is_binary_op(arg: &[String], variant: &str) -> bool {
    arg.len() >= 3
        && arg[arg.len() - 3] == "BinaryOp"
        && arg[arg.len() - 2] == "::"
        && arg[arg.len() - 1] == variant
}

fn is_pair(a: Option<&str>, b: Option<&str>, norm_ident: &str, floor_tokens: &BTreeSet<String>) -> bool {
    (a == Some(norm_ident) && b.is_some_and(|x| floor_tokens.contains(x)))
        || (a.is_some_and(|x| floor_tokens.contains(x)) && b == Some(norm_ident))
}

fn has_relative_floor_mul(tokens: &[String], norm_ident: &str, floor_tokens: &BTreeSet<String>) -> bool {
    for i in 0..tokens.len() {
        if i >= 1
            && tokens[i] == "."
            && tokens.get(i + 1).map(String::as_str) == Some("try_binary")
            && let Some(close) = find_matching_token_paren(tokens, i + 2)
        {
            let args = split_token_args(&tokens[i + 3..close]);
            if args.len() == 2
                && is_binary_op(args[1], "Mul")
                && is_pair(Some(tokens[i - 1].as_str()), unwrap_single_ident(args[0]), norm_ident, floor_tokens)
            {
                return true;
            }
        }
        if tokens[i] == "mul"
            && let Some(close) = find_matching_token_paren(tokens, i + 1)
        {
            let args = split_token_args(&tokens[i + 2..close]);
            if args.len() == 2
                && is_pair(unwrap_single_ident(args[0]), unwrap_single_ident(args[1]), norm_ident, floor_tokens)
            {
                return true;
            }
        }
        if i >= 1
            && tokens[i] == "*"
            && i + 1 < tokens.len()
            && is_pair(Some(tokens[i - 1].as_str()), Some(tokens[i + 1].as_str()), norm_ident, floor_tokens)
        {
            return true;
        }
    }
    false
}

fn has_cap_min_or_clamp(tokens: &[String], cap_tokens: &BTreeSet<String>, allow_try_minimum: bool) -> bool {
    for i in 0..tokens.len() {
        if tokens[i] != "." {
            continue;
        }
        let Some(method) = tokens.get(i + 1).map(String::as_str) else { continue };
        let Some(close) = find_matching_token_paren(tokens, i + 2) else { continue };
        let args = split_token_args(&tokens[i + 3..close]);
        match method {
            "min" if args.len() == 1 && unwrap_single_ident(args[0]).is_some_and(|a| cap_tokens.contains(a)) => {
                return true;
            }
            "clamp" if args.len() == 2 && unwrap_single_ident(args[1]).is_some_and(|a| cap_tokens.contains(a)) => {
                return true;
            }
            "try_minimum"
                if allow_try_minimum
                    && args.len() == 1
                    && unwrap_single_ident(args[0]).is_some_and(|a| cap_tokens.contains(a)) =>
            {
                return true;
            }
            "try_binary"
                if allow_try_minimum
                    && args.len() == 2
                    && is_binary_op(args[1], "Min")
                    && (unwrap_single_ident(args[0]).is_some_and(|a| cap_tokens.contains(a))
                        || (i >= 1 && cap_tokens.contains(&tokens[i - 1]))) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Check 4b: `abliterate/project.rs::rescale_norms` binds relative floor multiplication & cap clamp.
pub(crate) fn check_rescale_norms_bounded(path: &str, project_rs: &str) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(project_rs), "fn rescale_norms")
        .map_err(|e| format!("{path} (`fn rescale_norms`): {e}"))?;
    let tokens = tokenize_code(&body);
    let rel_floor_tokens = direct_let_aliases(&tokens, "NORM_PRESERVE_REL_FLOOR");
    let cap_tokens = direct_let_aliases(&tokens, "NORM_PRESERVE_MAX_RATIO");
    let mut missing = Vec::new();
    if !has_relative_floor_mul(&tokens, "norm_orig", &rel_floor_tokens) {
        missing.push("relative norm floor multiplication (`NORM_PRESERVE_REL_FLOOR` * `norm_orig`)");
    }
    if !has_cap_min_or_clamp(&tokens, &cap_tokens, true) {
        missing.push("max-ratio clamp (`NORM_PRESERVE_MAX_RATIO` passed to min/try_minimum/BinaryOp::Min)");
    }
    if !missing.is_empty() {
        return Err(format!("{path} (`fn rescale_norms`): missing {}", missing.join("; ")));
    }
    Ok(())
}

/// Check 4b: `wsp/ops.rs::compute_projected_col` binds relative floor multiplication & cap clamp.
pub(crate) fn check_compute_projected_col_bounded(path: &str, ops_rs: &str) -> Result<(), String> {
    let body = extract_brace_block(&strip_comments_and_strings(ops_rs), "fn compute_projected_col")
        .map_err(|e| format!("{path} (`fn compute_projected_col`): {e}"))?;
    let tokens = tokenize_code(&body);
    let floor_tokens = direct_let_aliases(&tokens, "collinearity_floor");
    let cap_tokens = direct_let_aliases(&tokens, "NORM_PRESERVE_MAX_RATIO");
    let mut missing = Vec::new();
    if !has_relative_floor_mul(&tokens, "n_old", &floor_tokens) {
        missing.push("relative norm floor multiplication (`collinearity_floor` * `n_old`)");
    }
    if !has_cap_min_or_clamp(&tokens, &cap_tokens, false) {
        missing.push("max-ratio clamp (`NORM_PRESERVE_MAX_RATIO` passed to `.min(` / `.clamp(`)");
    }
    if !missing.is_empty() {
        return Err(format!("{path} (`fn compute_projected_col`): missing {}", missing.join("; ")));
    }
    Ok(())
}
