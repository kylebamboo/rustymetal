//! Pure-Rust PTX header/ABI validation and native CUDA tool-report verification for Fast targets.
//!
//! Compiles unconditionally on macOS, Linux, and Windows with zero CUDA driver dependency.

use super::fast::FastArchTarget;

/// Parsed top-level PTX header metadata extracted from non-comment PTX text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedPtxHeader {
    pub version: (u32, u32),
    pub target: String,
    pub address_size: u32,
}

/// Specific PTX validation failure reasons for diagnostic attribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxValidationError {
    /// Malformed, truncated, non-UTF-8, missing/interior NUL, duplicate/missing header directive.
    Malformed(String),
    /// Emitted `.target` does not match the exact required suffixed target (`sm_Xa`).
    TargetMismatch { actual: String, expected: &'static str },
    /// Emitted `.version` is strictly below the target row's minimum PTX ISA floor.
    VersionBelowFloor { actual: (u32, u32), required: (u32, u32) },
    /// Expected `.entry` symbol is missing or its parameter layout does not match the ABI contract.
    AbiMismatch(String),
}

impl core::fmt::Display for PtxValidationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "malformed Fast PTX: {m}"),
            Self::TargetMismatch { actual, expected } => {
                write!(f, "emitted PTX .target {actual} does not match expected {expected}")
            }
            Self::VersionBelowFloor { actual, required } => write!(
                f,
                "emitted PTX .version {}.{} is below required {}.{}",
                actual.0, actual.1, required.0, required.1
            ),
            Self::AbiMismatch(m) => write!(f, "Fast PTX entry/ABI mismatch: {m}"),
        }
    }
}

/// Strip `//` line comments and `/* ... */` block comments from PTX text while preserving newlines.
/// Fails on unterminated block comments.
fn strip_ptx_comments(text: &str) -> Result<String, PtxValidationError> {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        if in_string {
            let b = bytes[i];
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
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
                return Err(PtxValidationError::Malformed("unterminated block comment".into()));
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    Ok(out)
}

/// Parse and validate the unique `.version`, `.target`, and `.address_size` header directives
/// from NUL-terminated PTX bytes.
pub fn parse_ptx_header(ptx_bytes: &[u8]) -> Result<(ParsedPtxHeader, String), PtxValidationError> {
    if ptx_bytes.len() < 2 {
        return Err(PtxValidationError::Malformed("empty PTX image".into()));
    }
    if ptx_bytes.last() != Some(&0) {
        return Err(PtxValidationError::Malformed("PTX image missing terminal NUL".into()));
    }
    let body = &ptx_bytes[..ptx_bytes.len() - 1];
    if body.contains(&0) {
        return Err(PtxValidationError::Malformed("PTX image contains interior NUL".into()));
    }
    let text = core::str::from_utf8(body)
        .map_err(|_| PtxValidationError::Malformed("PTX image is not valid UTF-8".into()))?;
    let stripped = strip_ptx_comments(text)?;

    let mut version: Option<(u32, u32)> = None;
    let mut target: Option<String> = None;
    let mut address_size: Option<u32> = None;

    for raw_line in stripped.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens.first().copied() {
            Some(".version") => {
                if tokens.len() != 2 {
                    return Err(PtxValidationError::Malformed(format!(
                        "malformed .version directive: {line:?}"
                    )));
                }
                if version.is_some() {
                    return Err(PtxValidationError::Malformed("duplicate .version directive".into()));
                }
                let ver_tok = tokens[1];
                let Some((maj_s, min_s)) = ver_tok.split_once('.') else {
                    return Err(PtxValidationError::Malformed(format!(
                        "invalid .version token: {ver_tok:?}"
                    )));
                };
                if min_s.contains('.')
                    || maj_s.is_empty()
                    || min_s.is_empty()
                    || !maj_s.bytes().all(|b| b.is_ascii_digit())
                    || !min_s.bytes().all(|b| b.is_ascii_digit())
                {
                    return Err(PtxValidationError::Malformed(format!(
                        "invalid .version token: {ver_tok:?}"
                    )));
                }
                let maj = maj_s.parse::<u32>().map_err(|_| {
                    PtxValidationError::Malformed(format!("invalid .version major: {maj_s:?}"))
                })?;
                let min = min_s.parse::<u32>().map_err(|_| {
                    PtxValidationError::Malformed(format!("invalid .version minor: {min_s:?}"))
                })?;
                version = Some((maj, min));
            }
            Some(".target") => {
                if tokens.len() != 2 {
                    return Err(PtxValidationError::Malformed(format!(
                        "malformed .target directive: {line:?}"
                    )));
                }
                if target.is_some() {
                    return Err(PtxValidationError::Malformed("duplicate .target directive".into()));
                }
                let tgt = tokens[1].trim_end_matches(',');
                if tgt.is_empty() || tgt.contains(',') {
                    return Err(PtxValidationError::Malformed(format!(
                        "invalid .target token: {:?}",
                        tokens[1]
                    )));
                }
                target = Some(tgt.to_string());
            }
            Some(".address_size") => {
                if tokens.len() != 2 {
                    return Err(PtxValidationError::Malformed(format!(
                        "malformed .address_size directive: {line:?}"
                    )));
                }
                if address_size.is_some() {
                    return Err(PtxValidationError::Malformed(
                        "duplicate .address_size directive".into(),
                    ));
                }
                let bits = tokens[1].parse::<u32>().map_err(|_| {
                    PtxValidationError::Malformed(format!("invalid .address_size: {:?}", tokens[1]))
                })?;
                address_size = Some(bits);
            }
            _ => {}
        }
    }

    let version =
        version.ok_or_else(|| PtxValidationError::Malformed("missing .version directive".into()))?;
    let target =
        target.ok_or_else(|| PtxValidationError::Malformed("missing .target directive".into()))?;
    let address_size = address_size
        .ok_or_else(|| PtxValidationError::Malformed("missing .address_size directive".into()))?;
    if address_size != 64 {
        return Err(PtxValidationError::Malformed(format!(
            "unsupported .address_size {address_size} (expected 64)"
        )));
    }
    Ok((ParsedPtxHeader { version, target, address_size }, stripped))
}

/// Extract the declared byte sizes of `.param` declarations for a PTX `.entry <symbol>(...)`.
fn parse_entry_param_sizes(stripped_ptx: &str, entry_symbol: &str) -> Result<Vec<usize>, PtxValidationError> {
    let mut found_idx = None;
    let bytes = stripped_ptx.as_bytes();
    let mut search_from = 0;
    while let Some(pos) = stripped_ptx[search_from..].find(".entry") {
        let abs = search_from + pos;
        let after = &stripped_ptx[abs + ".entry".len()..];
        let after_ws = after.trim_start();
        if let Some(rest) = after_ws.strip_prefix(entry_symbol) {
            let next_ch = rest.chars().next();
            if matches!(next_ch, Some('(' | ' ' | '\t' | '\n' | '\r')) {
                found_idx = Some(abs + ".entry".len() + (after.len() - after_ws.len()) + entry_symbol.len());
                break;
            }
        }
        search_from = abs + ".entry".len();
    }
    let Some(after_name) = found_idx else {
        return Err(PtxValidationError::AbiMismatch(format!(
            "missing .entry {entry_symbol}"
        )));
    };
    let tail = &stripped_ptx[after_name..];
    let Some(open) = tail.find('(') else {
        return Err(PtxValidationError::AbiMismatch(format!(
            "entry {entry_symbol} missing parameter list"
        )));
    };
    let rest = &tail[open + 1..];
    let Some(close) = rest.find(')') else {
        return Err(PtxValidationError::AbiMismatch(format!(
            "entry {entry_symbol} has unterminated parameter list"
        )));
    };
    let _ = bytes;
    let params_str = &rest[..close];
    let mut sizes = Vec::new();
    for part in params_str.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.first().copied() != Some(".param") {
            return Err(PtxValidationError::AbiMismatch(format!(
                "unexpected parameter declaration in {entry_symbol}: {trimmed:?}"
            )));
        }
        let size = ptx_param_byte_size(&toks).ok_or_else(|| {
            PtxValidationError::AbiMismatch(format!(
                "cannot determine byte width of PTX parameter: {trimmed:?}"
            ))
        })?;
        sizes.push(size);
    }
    Ok(sizes)
}

fn ptx_param_byte_size(toks: &[&str]) -> Option<usize> {
    let mut elem_bytes: Option<usize> = None;
    let mut array_len: usize = 1;
    for &tok in toks {
        match tok {
            ".u8" | ".s8" | ".b8" => elem_bytes = Some(1),
            ".u16" | ".s16" | ".b16" | ".f16" => elem_bytes = Some(2),
            ".u32" | ".s32" | ".b32" | ".f32" => elem_bytes = Some(4),
            ".u64" | ".s64" | ".b64" | ".f64" => elem_bytes = Some(8),
            _ => {
                if let Some(bracket) = tok.find('[')
                    && let Some(end) = tok[bracket + 1..].find(']')
                {
                    let len_s = &tok[bracket + 1..bracket + 1 + end];
                    array_len = len_s.parse::<usize>().ok()?;
                }
            }
        }
    }
    elem_bytes?.checked_mul(array_len)
}

/// Strictly validate emitted Fast PTX bytes against target suffix, PTX ISA floor, entry symbol,
/// and expected parameter byte widths (if provided).
pub fn validate_fast_ptx(
    ptx_bytes: &[u8],
    expected_target: FastArchTarget,
    expected_entry: &str,
    expected_param_sizes: Option<&[usize]>,
) -> Result<ParsedPtxHeader, PtxValidationError> {
    let (header, stripped) = parse_ptx_header(ptx_bytes)?;
    if header.target != expected_target.sm_target() {
        return Err(PtxValidationError::TargetMismatch {
            actual: header.target,
            expected: expected_target.sm_target(),
        });
    }
    if !expected_target.meets_ptx_floor(header.version) {
        return Err(PtxValidationError::VersionBelowFloor {
            actual: header.version,
            required: expected_target.min_ptx_version(),
        });
    }
    let param_sizes = parse_entry_param_sizes(&stripped, expected_entry)?;
    if let Some(expected_sizes) = expected_param_sizes
        && param_sizes.as_slice() != expected_sizes
    {
        return Err(PtxValidationError::AbiMismatch(format!(
            "entry {expected_entry} param sizes {param_sizes:?} != expected {expected_sizes:?}"
        )));
    }
    Ok(header)
}

/// Evidence collected from native CUDA build tools (`cuobjdump` / `nvdisasm`) for a suffixed CUBIN.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeToolReport<'a> {
    pub target: FastArchTarget,
    pub entry_symbol: &'a str,
    pub compiler_version: (i32, i32),
    pub cuobjdump_header_output: &'a str,
    pub disasm_output: &'a str,
}

/// Verify native tool inspection output for a suffixed Fast CUBIN before admitting it to the manifest.
///
/// Rejects numeric-only arch reports (e.g. plain `sm_90` without `sm_90a` / accelerator metadata),
/// missing entry symbols, empty/stub bodies, cross-target opcodes, and multicast/cluster > 1 ops.
pub fn verify_native_tool_report(report: &NativeToolReport<'_>) -> Result<(), String> {
    if !report.target.meets_compiler_floor(report.compiler_version) {
        let min = report.target.min_compiler_version();
        return Err(format!(
            "compiler version {}.{} is below {}.{} floor for {}",
            report.compiler_version.0,
            report.compiler_version.1,
            min.0,
            min.1,
            report.target.sm_target()
        ));
    }
    let hdr = report.cuobjdump_header_output;
    let suffix = report.target.sm_target();
    let has_explicit_suffix = hdr.contains(suffix)
        || (hdr.contains(&format!("arch = {}", report.target.sm_target().trim_end_matches('a')))
            && (hdr.contains("EF_CUDA_SM_ACCEL")
                || hdr.contains("arch_accel")
                || hdr.contains("architecture_accelerated")));
    if !has_explicit_suffix {
        return Err(format!(
            "native tool report lacks explicit {suffix} suffix/accelerator proof"
        ));
    }
    if !report.disasm_output.contains(report.entry_symbol) {
        return Err(format!(
            "native disassembly missing entry symbol {}",
            report.entry_symbol
        ));
    }
    let lower = report.disasm_output.to_ascii_lowercase();
    // Reject multicast and cluster > 1 instructions unconditionally in Slice 2.
    for forbidden_cluster in ["multicast", "cta_group::2", "cluster.sync", "barrier.cluster"] {
        if lower.contains(forbidden_cluster) {
            return Err(format!(
                "forbidden cluster/multicast opcode `{forbidden_cluster}` in {suffix} image"
            ));
        }
    }
    // Verify family-specific opcode presence and reject cross-target opcodes.
    match report.target {
        FastArchTarget::Sm90a => {
            if !lower.contains("wgmma") && !lower.contains("hgmma") && !lower.contains("gmma") {
                return Err("sm_90a disassembly missing WGMMA instruction (stub/empty body)".into());
            }
            if lower.contains("tcgen05") || lower.contains("utcmma") {
                return Err("sm_90a disassembly contains forbidden tcgen05/Blackwell opcode".into());
            }
        }
        FastArchTarget::Sm100a => {
            if !lower.contains("tcgen05") && !lower.contains("utcmma") && !lower.contains("tcgen") {
                return Err("sm_100a disassembly missing tcgen05 instruction (stub/empty body)".into());
            }
            if lower.contains("wgmma") || lower.contains("hgmma") {
                return Err("sm_100a disassembly contains forbidden Hopper wgmma opcode".into());
            }
        }
        FastArchTarget::Sm120a => {
            if !lower.contains("mma.sync") && !lower.contains("hmma") {
                return Err("sm_120a disassembly missing warp MMA instruction (stub/empty body)".into());
            }
            for cross in ["wgmma", "hgmma", "tcgen05", "utcmma"] {
                if lower.contains(cross) {
                    return Err(format!(
                        "sm_120a disassembly contains forbidden cross-target opcode `{cross}`"
                    ));
                }
            }
        }
    }
    Ok(())
}
