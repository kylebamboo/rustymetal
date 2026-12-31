//! Pure-Rust, zero-dependency structured native `cuobjdump`/`nvdisasm` ELF header and
//! entry-scoped SASS disassembly verifier shared between `crates/metal` and
//! `crates/kernels/build.rs`.

use std::collections::HashMap;

/// Strip `/* ... */`, `// ...`, and `# ...` comments from ELF header text, emitting whitespace
/// separators so `arch = sm_100/* c */a` splits into separate tokens and fails validation.
fn strip_elf_comments(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push_str(&input[chunk_start..i]);
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err("unterminated block comment in ELF header output".into());
            }
            out.push(' ');
            chunk_start = i;
            continue;
        }
        if (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || bytes[i] == b'#' {
            out.push_str(&input[chunk_start..i]);
            out.push(' ');
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            chunk_start = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&input[chunk_start..]);
    Ok(out)
}

/// Strip multiline `/* ... */` and `// ...` comments from SASS disassembly BEFORE recognizing
/// section headers, function boundaries, labels, or mnemonics. Preserves ONLY single-line hex
/// offset annotations `/*<hex>*/` (pure ASCII hex digits, e.g. `/*0010*/`).
fn strip_sass_comments(disasm: &str) -> Result<String, String> {
    let bytes = disasm.as_bytes();
    let mut out = String::with_capacity(disasm.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push_str(&disasm[chunk_start..i]);
            let comment_start = i;
            let inner_start = i + 2;
            let mut j = inner_start;
            let mut closed = false;
            while j + 1 < bytes.len() {
                if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed {
                return Err("unterminated block comment in SASS disassembly".into());
            }
            let inner = &bytes[inner_start..j];
            let is_hex_offset = !inner.is_empty()
                && inner.len() <= 16
                && inner.iter().all(|b| b.is_ascii_hexdigit());
            if is_hex_offset {
                out.push_str(&disasm[comment_start..j + 2]);
            } else {
                for &b in inner {
                    if b == b'\n' {
                        out.push('\n');
                    }
                }
                out.push(' ');
            }
            i = j + 2;
            chunk_start = i;
            continue;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            out.push_str(&disasm[chunk_start..i]);
            out.push(' ');
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            chunk_start = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&disasm[chunk_start..]);
    Ok(out)
}

/// Extract an anchored structured `arch` field from the start of a trimmed ELF header line.
/// Rejects trailing junk tokens (such as `arch = sm_100 a` produced by `sm_100/*c*/a`).
fn extract_anchored_arch_token(line: &str) -> Result<Option<&str>, String> {
    let trimmed = line.trim();
    let Some(rest) = trimmed
        .strip_prefix("arch =")
        .or_else(|| trimmed.strip_prefix("arch:"))
        .or_else(|| trimmed.strip_prefix("Architecture:"))
        .or_else(|| trimmed.strip_prefix("ELF header:").and_then(|r| r.trim().strip_prefix("arch =")))
        .or_else(|| trimmed.strip_prefix("ELF header:").and_then(|r| r.trim().strip_prefix("arch:")))
    else {
        return Ok(None);
    };
    let after_key = rest.trim();
    let mut parts = after_key.split(|c: char| c.is_whitespace() || c == ',' || c == ';');
    let Some(tok) = parts.next() else {
        return Err("empty arch field in ELF header".into());
    };
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(format!("malformed arch token `{tok}` in ELF header"));
    }
    let remainder = after_key[tok.len()..].trim().trim_start_matches([',', ';']).trim();
    if !remainder.is_empty() {
        let lower_rem = remainder.to_ascii_lowercase();
        let allowed_tail = lower_rem.starts_with("flags")
            || lower_rem.starts_with("e_flags")
            || lower_rem.starts_with("headerflags");
        if !allowed_tail {
            return Err(format!(
                "unexpected trailing token `{remainder}` after arch `{tok}` in ELF header"
            ));
        }
    }
    Ok(Some(tok))
}

fn line_has_anchored_accel_flag(line: &str, expected_suffix: &str) -> bool {
    let trimmed = line.trim();
    let lower_head = trimmed.to_ascii_lowercase();
    let is_flag_line = lower_head.starts_with("flags")
        || lower_head.starts_with("e_flags")
        || lower_head.starts_with("headerflags")
        || lower_head.starts_with("elf header:")
        || lower_head.starts_with("arch =")
        || lower_head.starts_with("arch:");
    if !is_flag_line {
        return false;
    }
    let num = expected_suffix
        .strip_prefix("sm_")
        .and_then(|s| s.strip_suffix('a'))
        .unwrap_or("");
    let specific_flag = format!("EF_CUDA_SM{num}_ACCEL");
    trimmed
        .split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '|' | '(' | ')' | '[' | ']' | '=' | ':')
        })
        .any(|tok| {
            tok == "EF_CUDA_SM_ACCEL"
                || tok == specific_flag
                || tok == "arch_accel"
                || tok == "architecture_accelerated"
        })
}

fn is_elf_flags_key(k: &str) -> bool {
    k.eq_ignore_ascii_case("flags")
        || k.eq_ignore_ascii_case("e_flags")
        || k.eq_ignore_ascii_case("headerflags")
}

/// Extract anchored `sm` and `flags`/`e_flags`/`headerflags` fields from one line inside a
/// standalone `64bit elf:` record emitted by `cuobjdump --dump-elf <cubin>`.
fn parse_standalone_elf_line<'a>(
    line: &'a str,
    sm_values: &mut Vec<&'a str>,
    has_flags: &mut bool,
) -> Result<(), String> {
    let trimmed = line.trim();
    let body = if trimmed.len() >= "64bit elf:".len()
        && trimmed[.."64bit elf:".len()].eq_ignore_ascii_case("64bit elf:")
    {
        trimmed["64bit elf:".len()..].trim()
    } else {
        trimmed
    };
    if body.is_empty() {
        return Ok(());
    }

    // Check single-key anchored lines first: `sm = 100`, `sm=100`, `flags = 0x...`, `headerflags = ...`.
    if let Some((lhs, rhs)) = body.split_once('=') {
        let key = lhs.trim();
        let val = rhs.trim();
        if key.eq_ignore_ascii_case("sm") {
            let mut toks = val.split(|c: char| c.is_whitespace() || c == ',' || c == ';');
            let Some(v0) = toks.next().filter(|s| !s.is_empty()) else {
                return Err("empty sm= value in 64bit elf record".into());
            };
            if !v0.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(format!("malformed sm= value `{v0}` in 64bit elf record"));
            }
            let rest = val[v0.len()..].trim().trim_start_matches([',', ';']).trim();
            sm_values.push(v0);
            if rest.is_empty() {
                return Ok(());
            }
            if !rest.contains('=') {
                return Err(format!(
                    "unexpected trailing token `{rest}` after sm={v0} in 64bit elf record"
                ));
            }
            return parse_standalone_elf_line(rest, sm_values, has_flags);
        }
        if is_elf_flags_key(key) {
            if !val.is_empty() {
                *has_flags = true;
                if val.contains('=')
                    && let Some(v0) =
                        val.split(|c: char| c.is_whitespace() || c == ',' || c == ';').next()
                {
                    let rest = val[v0.len()..].trim().trim_start_matches([',', ';']).trim();
                    if !rest.is_empty() {
                        return parse_standalone_elf_line(rest, sm_values, has_flags);
                    }
                }
            }
            return Ok(());
        }
    }

    // Fallback for multi-field `64bit elf: type=2, abi=7, sm=100, flags=0x...` header lines.
    let tokens: Vec<&str> = body
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .filter(|t| !t.is_empty())
        .collect();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx];
        if let Some((k, v)) = tok.split_once('=') {
            if k.eq_ignore_ascii_case("sm") {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    return Err(format!("malformed sm= token `{tok}` in 64bit elf record"));
                }
                sm_values.push(v);
            } else if is_elf_flags_key(k) && !v.is_empty() {
                *has_flags = true;
            }
            idx += 1;
        } else if idx + 2 < tokens.len() && tokens[idx + 1] == "=" {
            let k = tok;
            let v = tokens[idx + 2];
            if k.eq_ignore_ascii_case("sm") {
                if !v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    return Err(format!("malformed sm = `{v}` in 64bit elf record"));
                }
                sm_values.push(v);
            } else if is_elf_flags_key(k) {
                *has_flags = true;
            }
            idx += 3;
        } else {
            idx += 1;
        }
    }
    Ok(())
}

fn verify_elf_header_records(header_output: &str, expected_suffix: &str) -> Result<(), String> {
    let cleaned = strip_elf_comments(header_output)?;
    let plain_numeric = expected_suffix.trim_end_matches('a');
    let expected_num = plain_numeric.strip_prefix("sm_").unwrap_or("");
    let expected_num_a = format!("{expected_num}a");

    // Group lines into structured ELF header records so accelerator/header flags belong to the
    // same record as their `arch = sm_XX` or standalone `64bit elf:` `sm=<N>` field.
    let mut records: Vec<Vec<&str>> = vec![Vec::new()];
    for raw in cleaned.lines() {
        let line = raw.trim();
        let lower = line.to_ascii_lowercase();
        let starts_new = line.is_empty()
            || line.starts_with("Fatbin ")
            || line.starts_with("ELF file ")
            || line.starts_with("Elf file ")
            || line.starts_with("ELF file:")
            || line.starts_with("Elf file:")
            || lower.starts_with("64bit elf:")
            || lower.starts_with("32bit elf:")
            || line.starts_with("---");
        if starts_new {
            if !records.last().is_none_or(Vec::is_empty) {
                records.push(Vec::new());
            }
            if !line.is_empty()
                && !line.starts_with("---")
                && let Some(rec) = records.last_mut()
            {
                rec.push(line);
            }
        } else if let Some(rec) = records.last_mut() {
            rec.push(line);
        }
    }

    let mut matched = false;
    for rec in records.into_iter().filter(|r| !r.is_empty()) {
        let rec_accel = rec.iter().any(|l| line_has_anchored_accel_flag(l, expected_suffix));
        let is_standalone_64 = rec
            .first()
            .is_some_and(|l| l.to_ascii_lowercase().starts_with("64bit elf:"));

        for &line in &rec {
            if let Some(arch_tok) = extract_anchored_arch_token(line)? {
                if arch_tok == expected_suffix || (arch_tok == plain_numeric && rec_accel) {
                    matched = true;
                } else {
                    return Err(format!(
                        "native ELF header reports conflicting arch `{arch_tok}` (expected {expected_suffix})"
                    ));
                }
            }
        }

        if is_standalone_64 {
            let mut sm_values = Vec::new();
            let mut has_flags = false;
            for &line in &rec {
                parse_standalone_elf_line(line, &mut sm_values, &mut has_flags)?;
            }
            for &sm_val in &sm_values {
                let sm_ok = sm_val == expected_num
                    || sm_val == expected_num_a
                    || sm_val == plain_numeric
                    || sm_val == expected_suffix;
                if !sm_ok {
                    return Err(format!(
                        "standalone 64bit elf header reports conflicting sm={sm_val} (expected {expected_num} for {expected_suffix})"
                    ));
                }
            }
            if !sm_values.is_empty() && has_flags {
                matched = true;
            }
        }
    }
    if !matched {
        return Err(format!(
            "native tool report lacks anchored structured `arch = {expected_suffix}` or standalone `64bit elf:` `sm={expected_num}` + `flags =` proof"
        ));
    }
    Ok(())
}

fn extract_sass_entry_lines(
    disasm: &str,
    expected_suffix: &str,
    entry_symbol: &str,
) -> Result<Vec<String>, String> {
    let stripped = strip_sass_comments(disasm)?;
    let mut current_code_arch: Option<String> = None;
    let mut current_func: Option<String> = None;
    let mut active_lines: Vec<String> = Vec::new();
    let mut found_body: Option<(Option<String>, Vec<String>)> = None;

    let flush = |current_func: &mut Option<String>,
                 current_code_arch: &Option<String>,
                 active_lines: &mut Vec<String>,
                 found_body: &mut Option<(Option<String>, Vec<String>)>|
     -> Result<(), String> {
        if current_func.take().as_deref() == Some(entry_symbol) {
            if found_body.is_some() {
                return Err(format!("duplicate native disassembly section for {entry_symbol}"));
            }
            *found_body = Some((current_code_arch.clone(), core::mem::take(active_lines)));
        } else {
            active_lines.clear();
        }
        Ok(())
    };

    for raw_line in stripped.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("code for ") {
            flush(&mut current_func, &current_code_arch, &mut active_lines, &mut found_body)?;
            let arch = rest.split_whitespace().next().unwrap_or("");
            current_code_arch = if arch.is_empty() { None } else { Some(arch.to_string()) };
            continue;
        }
        if let Some(rest) = line.strip_prefix("Function :") {
            flush(&mut current_func, &current_code_arch, &mut active_lines, &mut found_body)?;
            let name = rest.split_whitespace().next().unwrap_or("");
            current_func = if name.is_empty() { None } else { Some(name.to_string()) };
            continue;
        }
        if let Some(rest) = line.strip_prefix(".text.")
            && let Some(name) = rest.strip_suffix(':')
            && !name.is_empty()
            && !name.contains(char::is_whitespace)
        {
            flush(&mut current_func, &current_code_arch, &mut active_lines, &mut found_body)?;
            current_func = Some(name.to_string());
            continue;
        }
        if current_func.as_deref() == Some(entry_symbol) {
            active_lines.push(line.to_string());
        }
    }
    flush(&mut current_func, &current_code_arch, &mut active_lines, &mut found_body)?;

    let Some((arch_opt, lines)) = found_body else {
        return Err(format!("native disassembly missing Function section for {entry_symbol}"));
    };
    let Some(arch) = arch_opt else {
        return Err(format!(
            "native disassembly section for {entry_symbol} lacks enclosing `code for {expected_suffix}` header"
        ));
    };
    if arch != expected_suffix {
        return Err(format!(
            "native disassembly `code for {arch}` does not match expected {expected_suffix}"
        ));
    }
    Ok(lines)
}

struct ParsedSassInstr {
    raw_line: String,
    is_predicated: bool,
    mnemonic: String,
    operands: Vec<String>,
}

enum SassItem {
    Label(String),
    Instr(ParsedSassInstr),
}

fn parse_sass_items(entry_lines: &[String]) -> Vec<SassItem> {
    let mut items = Vec::new();
    for line in entry_lines {
        let mut s = line.trim();
        if s.is_empty() {
            continue;
        }
        let mut pc_label: Option<String> = None;
        while let Some(rest) = s.strip_prefix("/*") {
            let Some(end) = rest.find("*/") else {
                break;
            };
            let inner = &rest[..end];
            if !inner.is_empty()
                && inner.bytes().all(|b| b.is_ascii_hexdigit())
                && let Ok(pc) = u64::from_str_radix(inner, 16)
            {
                pc_label = Some(format!("0x{pc:x}"));
            }
            s = rest[end + 2..].trim_start();
        }
        if let Some(lbl) = pc_label {
            items.push(SassItem::Label(lbl));
        }
        if s.is_empty() || s.chars().all(|c| c == '.') {
            continue;
        }
        if s.ends_with(':') && !s.contains(char::is_whitespace) {
            let name = s.trim_end_matches(':');
            if !name.is_empty() {
                items.push(SassItem::Label(name.to_string()));
            }
            continue;
        }
        if s.starts_with('.') {
            continue;
        }
        // Strip dual-issue braces `{ ... }` if present on real cuobjdump SASS lines.
        let cleaned = s.trim_start_matches('{').trim_end_matches('}').trim();
        if cleaned.is_empty() || cleaned.starts_with('.') {
            continue;
        }
        let mut parts = cleaned.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        let (is_predicated, raw_op) = if first.starts_with('@') {
            let Some(op) = parts.next() else {
                continue;
            };
            (true, op)
        } else {
            (false, first)
        };
        let mnemonic = raw_op.trim_end_matches([';', '}']).to_string();
        if mnemonic.is_empty() {
            continue;
        }
        let operands: Vec<String> = parts
            .map(|p| p.trim_matches(|c: char| matches!(c, ',' | ';' | '`' | '(' | ')' | '}')).to_string())
            .filter(|p| !p.is_empty())
            .collect();
        items.push(SassItem::Instr(ParsedSassInstr {
            raw_line: cleaned.to_string(),
            is_predicated,
            mnemonic,
            operands,
        }));
    }
    items
}

#[derive(Default)]
struct SassBlock {
    instr_indices: Vec<usize>,
    fallthrough: Option<usize>,
    branch_candidates: Vec<String>,
}

fn normalize_sass_target_token(tok: &str) -> String {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X"))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
        && let Ok(v) = u64::from_str_radix(hex, 16)
    {
        return format!("0x{v:x}");
    }
    tok.to_string()
}

fn compute_reachable_sass_instrs(items: &[SassItem]) -> (Vec<&ParsedSassInstr>, Vec<bool>) {
    let mut instrs: Vec<&ParsedSassInstr> = Vec::new();
    let mut blocks: Vec<SassBlock> = vec![SassBlock::default()];
    let mut label_to_block: HashMap<String, usize> = HashMap::new();
    let mut cur = 0usize;
    let mut open_fallthrough = true;

    for item in items {
        match item {
            SassItem::Label(name) => {
                if !blocks[cur].instr_indices.is_empty() || !open_fallthrough {
                    let next = blocks.len();
                    if open_fallthrough {
                        blocks[cur].fallthrough = Some(next);
                    }
                    blocks.push(SassBlock::default());
                    cur = next;
                    open_fallthrough = true;
                }
                label_to_block.insert(name.clone(), cur);
            }
            SassItem::Instr(ins) => {
                if !open_fallthrough {
                    let next = blocks.len();
                    blocks.push(SassBlock::default());
                    cur = next;
                    open_fallthrough = true;
                }
                let ins_idx = instrs.len();
                instrs.push(ins);
                blocks[cur].instr_indices.push(ins_idx);

                let lower = ins.mnemonic.to_ascii_lowercase();
                let base = lower.split('.').next().unwrap_or("");
                if !ins.is_predicated && matches!(base, "exit" | "ret") {
                    open_fallthrough = false;
                } else if base == "bra" {
                    blocks[cur].branch_candidates =
                        ins.operands.iter().map(|t| normalize_sass_target_token(t)).collect();
                    if ins.is_predicated {
                        let next = blocks.len();
                        blocks[cur].fallthrough = Some(next);
                        blocks.push(SassBlock::default());
                        cur = next;
                        open_fallthrough = true;
                    } else {
                        open_fallthrough = false;
                    }
                }
            }
        }
    }

    let mut block_reachable = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    block_reachable[0] = true;
    while let Some(b) = stack.pop() {
        if let Some(ft) = blocks[b].fallthrough
            && !block_reachable[ft]
        {
            block_reachable[ft] = true;
            stack.push(ft);
        }
        for cand in &blocks[b].branch_candidates {
            if let Some(&dst) = label_to_block.get(cand)
                && !block_reachable[dst]
            {
                block_reachable[dst] = true;
                stack.push(dst);
            }
        }
    }

    let mut instr_reachable = vec![false; instrs.len()];
    for (b_idx, blk) in blocks.iter().enumerate() {
        if block_reachable[b_idx] {
            for &ii in &blk.instr_indices {
                instr_reachable[ii] = true;
            }
        }
    }
    (instrs, instr_reachable)
}

fn is_dotted_prefix(lower: &str, prefix: &str) -> bool {
    lower == prefix
        || (lower.starts_with(prefix) && lower.as_bytes().get(prefix.len()) == Some(&b'.'))
}

fn is_hopper_wgmma_family(base: &str) -> bool {
    matches!(base, "gmma" | "hgmma" | "qgmma" | "igmma" | "bgmma" | "wgmma")
}

fn is_blackwell_tcgen05_family(base: &str) -> bool {
    matches!(base, "utchmma" | "utcqmma" | "utcimma" | "utcomma" | "utcmma" | "tcgen05")
}

/// Verify structured native `cuobjdump`/`nvdisasm` ELF header and entry-scoped SASS disassembly.
pub fn verify_native_tool_report_core(
    expected_suffix: &str,
    min_compiler: (i32, i32),
    entry_symbol: &str,
    compiler_version: (i32, i32),
    cuobjdump_header_output: &str,
    disasm_output: &str,
) -> Result<(), String> {
    let meets_compiler = compiler_version.0 > min_compiler.0
        || (compiler_version.0 == min_compiler.0 && compiler_version.1 >= min_compiler.1);
    if !meets_compiler {
        return Err(format!(
            "compiler version {}.{} is below {}.{} floor for {expected_suffix}",
            compiler_version.0, compiler_version.1, min_compiler.0, min_compiler.1
        ));
    }
    verify_elf_header_records(cuobjdump_header_output, expected_suffix)?;
    let entry_lines = extract_sass_entry_lines(disasm_output, expected_suffix, entry_symbol)?;
    let items = parse_sass_items(&entry_lines);
    let (instrs, reachable) = compute_reachable_sass_instrs(&items);

    let mut has_reachable_mma = false;
    for (ins, is_reach) in instrs.into_iter().zip(reachable) {
        let lower_line = ins.raw_line.to_ascii_lowercase();
        for forbidden_cluster in [
            "multicast",
            "cta_group::2",
            "cluster.sync",
            "barrier.cluster",
            "cga_sync",
        ] {
            if lower_line.contains(forbidden_cluster) {
                return Err(format!(
                    "forbidden cluster/multicast opcode `{forbidden_cluster}` in {entry_symbol}"
                ));
            }
        }
        let lower = ins.mnemonic.to_ascii_lowercase();
        let base = lower.split('.').next().unwrap_or("");
        match expected_suffix {
            "sm_90a" => {
                if is_blackwell_tcgen05_family(base) {
                    return Err(format!(
                        "sm_90a entry {entry_symbol} contains forbidden Blackwell opcode `{}`",
                        ins.mnemonic
                    ));
                }
                if is_reach
                    && (matches!(base, "gmma" | "hgmma" | "qgmma" | "igmma" | "bgmma")
                        || is_dotted_prefix(&lower, "wgmma.mma_async"))
                {
                    has_reachable_mma = true;
                }
            }
            "sm_100a" => {
                if is_hopper_wgmma_family(base) {
                    return Err(format!(
                        "sm_100a entry {entry_symbol} contains forbidden Hopper opcode `{}`",
                        ins.mnemonic
                    ));
                }
                if is_reach
                    && (matches!(base, "utchmma" | "utcqmma" | "utcimma" | "utcomma" | "utcmma")
                        || is_dotted_prefix(&lower, "tcgen05.mma"))
                {
                    has_reachable_mma = true;
                }
            }
            "sm_120a" => {
                if is_hopper_wgmma_family(base) || is_blackwell_tcgen05_family(base) {
                    return Err(format!(
                        "sm_120a entry {entry_symbol} contains forbidden cross-target opcode `{}`",
                        ins.mnemonic
                    ));
                }
                if is_reach && (base == "hmma" || is_dotted_prefix(&lower, "mma.sync")) {
                    has_reachable_mma = true;
                }
            }
            _ => {
                return Err(format!("unsupported Fast target suffix: {expected_suffix:?}"));
            }
        }
    }
    if !has_reachable_mma {
        return Err(format!(
            "{expected_suffix} entry {entry_symbol} missing reachable required MMA opcode (stub/empty/post-EXIT body)"
        ));
    }
    Ok(())
}
