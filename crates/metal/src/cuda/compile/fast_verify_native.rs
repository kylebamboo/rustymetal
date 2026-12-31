//! Pure-Rust, zero-dependency structured native `cuobjdump`/`nvdisasm` ELF header and
//! entry-scoped SASS disassembly verifier shared between `crates/metal` and
//! `crates/kernels/build.rs`.

fn extract_arch_token_from_line(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    for prefix in ["arch =", "arch:", "Architecture:"] {
        if let Some(pos) = trimmed.find(prefix) {
            let after = trimmed[pos + prefix.len()..].trim();
            let tok = after.split(|c: char| c.is_whitespace() || c == ',' || c == ';').next()?;
            if !tok.is_empty() {
                return Some(tok);
            }
        }
    }
    None
}

fn has_structured_accel_flag(hdr: &str, expected_suffix: &str) -> bool {
    let num = expected_suffix
        .strip_prefix("sm_")
        .and_then(|s| s.strip_suffix('a'))
        .unwrap_or("");
    let specific_flag = format!("EF_CUDA_SM{num}_ACCEL");
    hdr.lines().any(|line| {
        line.split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | '|' | '(' | ')' | '[' | ']' | '=')
        })
        .any(|tok| {
            tok == "EF_CUDA_SM_ACCEL"
                || tok == specific_flag
                || tok == "arch_accel"
                || tok == "architecture_accelerated"
        })
    })
}

fn extract_sass_entry_lines<'a>(
    disasm: &'a str,
    expected_suffix: &str,
    entry_symbol: &str,
) -> Result<Vec<&'a str>, String> {
    let mut current_code_arch: Option<&str> = None;
    let mut current_func: Option<&str> = None;
    let mut active_lines: Vec<&'a str> = Vec::new();
    let mut found_body: Option<(Option<&str>, Vec<&'a str>)> = None;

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
    if let Some(arch) = arch_opt
        && arch != expected_suffix
    {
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

    let plain_numeric = expected_suffix.trim_end_matches('a');
    let mut matched_exact_suffix = false;
    let mut matched_plain_with_accel = false;
    let has_accel = has_structured_accel_flag(cuobjdump_header_output, expected_suffix);
    for line in cuobjdump_header_output.lines() {
        if let Some(arch_tok) = extract_arch_token_from_line(line) {
            if arch_tok == expected_suffix {
                matched_exact_suffix = true;
            } else if arch_tok == plain_numeric && has_accel {
                matched_plain_with_accel = true;
            } else {
                return Err(format!(
                    "native ELF header reports conflicting arch `{arch_tok}` (expected {expected_suffix})"
                ));
            }
        }
    }
    if !matched_exact_suffix && !matched_plain_with_accel {
        return Err(format!(
            "native tool report lacks structured `arch = {expected_suffix}` suffix/accelerator proof"
        ));
    }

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
        match expected_suffix {
            "sm_90a" => {
                if lower.starts_with("tcgen05") || lower.starts_with("utcmma") {
                    return Err(format!(
                        "sm_90a entry {entry_symbol} contains forbidden tcgen05 opcode `{mnemonic}`"
                    ));
                }
                if lower.starts_with("wgmma")
                    || lower.starts_with("hgmma")
                    || lower.starts_with("gmma")
                {
                    has_family_mma = true;
                }
            }
            "sm_100a" => {
                if lower.starts_with("wgmma")
                    || lower.starts_with("hgmma")
                    || lower.starts_with("gmma")
                {
                    return Err(format!(
                        "sm_100a entry {entry_symbol} contains forbidden wgmma opcode `{mnemonic}`"
                    ));
                }
                if lower.starts_with("tcgen05")
                    || lower.starts_with("utcmma")
                    || lower.starts_with("tcgen")
                {
                    has_family_mma = true;
                }
            }
            "sm_120a" => {
                if lower.starts_with("wgmma")
                    || lower.starts_with("hgmma")
                    || lower.starts_with("gmma")
                    || lower.starts_with("tcgen05")
                    || lower.starts_with("utcmma")
                {
                    return Err(format!(
                        "sm_120a entry {entry_symbol} contains forbidden cross-target opcode `{mnemonic}`"
                    ));
                }
                if lower.starts_with("mma.sync") || lower.starts_with("hmma") {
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
