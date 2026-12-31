//! Pure-Rust, zero-dependency structured native `cuobjdump`/`nvdisasm` ELF header and
//! entry-scoped SASS disassembly verifier shared between `crates/metal` and
//! `crates/kernels/build.rs`.

/// Strip `/* ... */`, `// ...`, and `# ...` comments from ELF header text so comment lookalikes
/// like `// arch = sm_100a` can never satisfy structured architecture proof.
fn strip_elf_comments(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            } else {
                break;
            }
            continue;
        }
        if (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Extract an anchored structured `arch` field from the start of a trimmed ELF header line.
fn extract_anchored_arch_token(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed
        .strip_prefix("arch =")
        .or_else(|| trimmed.strip_prefix("arch:"))
        .or_else(|| trimmed.strip_prefix("Architecture:"))
        .or_else(|| trimmed.strip_prefix("ELF header:").and_then(|r| r.trim().strip_prefix("arch =")))
        .or_else(|| trimmed.strip_prefix("ELF header:").and_then(|r| r.trim().strip_prefix("arch:")))?;
    let tok = rest.trim().split(|c: char| c.is_whitespace() || c == ',' || c == ';').next()?;
    if !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some(tok)
    } else {
        None
    }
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

fn verify_elf_header_records(header_output: &str, expected_suffix: &str) -> Result<(), String> {
    let cleaned = strip_elf_comments(header_output);
    let plain_numeric = expected_suffix.trim_end_matches('a');

    // Group lines into structured ELF header records so accelerator flags must belong to the same
    // record as their `arch = sm_XX` field.
    let mut records: Vec<Vec<&str>> = vec![Vec::new()];
    for raw in cleaned.lines() {
        let line = raw.trim();
        let starts_new = line.is_empty()
            || line.starts_with("Fatbin ")
            || line.starts_with("ELF file ")
            || line.starts_with("Elf file ")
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
        for line in rec {
            if let Some(arch_tok) = extract_anchored_arch_token(line) {
                if arch_tok == expected_suffix || (arch_tok == plain_numeric && rec_accel) {
                    matched = true;
                } else {
                    return Err(format!(
                        "native ELF header reports conflicting arch `{arch_tok}` (expected {expected_suffix})"
                    ));
                }
            }
        }
    }
    if !matched {
        return Err(format!(
            "native tool report lacks anchored structured `arch = {expected_suffix}` suffix/accelerator proof"
        ));
    }
    Ok(())
}

fn extract_sass_entry_lines<'a>(
    disasm: &'a str,
    expected_suffix: &str,
    entry_symbol: &str,
) -> Result<Vec<&'a str>, String> {
    let mut current_code_arch: Option<&'a str> = None;
    let mut current_func: Option<&'a str> = None;
    let mut active_lines: Vec<&'a str> = Vec::new();
    let mut found_body: Option<(Option<&'a str>, Vec<&'a str>)> = None;

    let flush = |current_func: &mut Option<&'a str>,
                 current_code_arch: Option<&'a str>,
                 active_lines: &mut Vec<&'a str>,
                 found_body: &mut Option<(Option<&'a str>, Vec<&'a str>)>|
     -> Result<(), String> {
        if current_func.take() == Some(entry_symbol) {
            if found_body.is_some() {
                return Err(format!("duplicate native disassembly section for {entry_symbol}"));
            }
            *found_body = Some((current_code_arch, core::mem::take(active_lines)));
        } else {
            active_lines.clear();
        }
        Ok(())
    };

    for raw_line in disasm.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("code for ") {
            flush(&mut current_func, current_code_arch, &mut active_lines, &mut found_body)?;
            let arch = rest.split_whitespace().next().unwrap_or("");
            current_code_arch = if arch.is_empty() { None } else { Some(arch) };
            continue;
        }
        if let Some(rest) = line.strip_prefix("Function :") {
            flush(&mut current_func, current_code_arch, &mut active_lines, &mut found_body)?;
            let name = rest.split_whitespace().next().unwrap_or("");
            current_func = if name.is_empty() { None } else { Some(name) };
            continue;
        }
        if let Some(rest) = line.strip_prefix(".text.")
            && let Some(name) = rest.strip_suffix(':')
            && !name.is_empty()
            && !name.contains(char::is_whitespace)
        {
            flush(&mut current_func, current_code_arch, &mut active_lines, &mut found_body)?;
            current_func = Some(name);
            continue;
        }
        if current_func == Some(entry_symbol) {
            active_lines.push(line);
        }
    }
    flush(&mut current_func, current_code_arch, &mut active_lines, &mut found_body)?;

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

fn extract_sass_mnemonic(line: &str) -> Option<&str> {
    let mut s = line.trim();
    if s.is_empty() || s.starts_with('.') || s.starts_with("//") || s.chars().all(|c| c == '.') {
        return None;
    }
    while let Some(rest) = s.strip_prefix("/*") {
        let end = rest.find("*/")?;
        s = rest[end + 2..].trim_start();
    }
    if let Some(pos) = s.find("//") {
        s = s[..pos].trim();
    }
    if let Some(pos) = s.find("/*") {
        s = s[..pos].trim();
    }
    if s.is_empty() || s.starts_with('.') || s.ends_with(':') {
        return None;
    }
    let mut parts = s.split_whitespace();
    let first = parts.next()?;
    let tok = if first.starts_with('@') { parts.next()? } else { first };
    let cleaned = tok.trim_end_matches(';');
    if cleaned.is_empty() { None } else { Some(cleaned) }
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

    let mut has_family_mma = false;
    for line in entry_lines {
        let Some(mnemonic) = extract_sass_mnemonic(line) else {
            continue;
        };
        let lower_line = line.to_ascii_lowercase();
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
        let lower = mnemonic.to_ascii_lowercase();
        let base = lower.split('.').next().unwrap_or("");
        match expected_suffix {
            "sm_90a" => {
                if is_blackwell_tcgen05_family(base) {
                    return Err(format!(
                        "sm_90a entry {entry_symbol} contains forbidden Blackwell opcode `{mnemonic}`"
                    ));
                }
                if matches!(base, "gmma" | "hgmma" | "qgmma" | "igmma" | "bgmma")
                    || is_dotted_prefix(&lower, "wgmma.mma_async")
                {
                    has_family_mma = true;
                }
            }
            "sm_100a" => {
                if is_hopper_wgmma_family(base) {
                    return Err(format!(
                        "sm_100a entry {entry_symbol} contains forbidden Hopper opcode `{mnemonic}`"
                    ));
                }
                if matches!(base, "utchmma" | "utcqmma" | "utcimma" | "utcomma" | "utcmma")
                    || is_dotted_prefix(&lower, "tcgen05.mma")
                {
                    has_family_mma = true;
                }
            }
            "sm_120a" => {
                if is_hopper_wgmma_family(base) || is_blackwell_tcgen05_family(base) {
                    return Err(format!(
                        "sm_120a entry {entry_symbol} contains forbidden cross-target opcode `{mnemonic}`"
                    ));
                }
                if base == "hmma" || is_dotted_prefix(&lower, "mma.sync") {
                    has_family_mma = true;
                }
            }
            _ => {
                return Err(format!("unsupported Fast target suffix: {expected_suffix:?}"));
            }
        }
    }
    if !has_family_mma {
        return Err(format!(
            "{expected_suffix} entry {entry_symbol} missing required MMA opcode (stub/empty body)"
        ));
    }
    Ok(())
}
