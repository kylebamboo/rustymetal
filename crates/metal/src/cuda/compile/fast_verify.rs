//! Pure-Rust, zero-dependency PTX tokenizing validator and entry-scoped native ELF/SASS verifier
//! shared between `crates/metal` runtime/JIT validation and `crates/kernels/build.rs` manifest
//! verification (single source of truth).
//!
//! Compiles identically with zero crate-local imports so `build.rs` and `crates/metal` enforce
//! byte-for-byte identical header, ABI layout, entry-body opcode, proxy-fence, and native ELF/SASS
//! contracts.

#[path = "fast_verify_entry.rs"]
mod entry;

/// Parsed top-level PTX header metadata extracted from tokenized PTX text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorePtxHeader {
    pub version: (u32, u32),
    pub target: String,
    pub address_size: u32,
}

/// Specific PTX validation failure reasons for diagnostic attribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorePtxError {
    Malformed(String),
    TargetMismatch { actual: String, expected: &'static str },
    VersionBelowFloor { actual: (u32, u32), required: (u32, u32) },
    AbiMismatch(String),
}

impl core::fmt::Display for CorePtxError {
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum PtxToken {
    Word(String),
    StringLit,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
}

/// Tokenize PTX text, treating `//` and `/* ... */` comments as whitespace token boundaries and
/// `"..."` string literals as opaque tokens.
fn tokenize_ptx(text: &str) -> Result<Vec<PtxToken>, CorePtxError> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment: acts as whitespace separator.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment: acts as whitespace separator (never glues adjacent tokens).
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(CorePtxError::Malformed("unterminated block comment".into()));
            }
            continue;
        }
        // Quoted string literal: completely opaque so fake `.entry`/`.target`/opcodes inside
        // `.file "..."` or debug strings can never match.
        if b == b'"' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' => {
                        if i + 1 >= bytes.len() {
                            return Err(CorePtxError::Malformed(
                                "unterminated escape in string literal".into(),
                            ));
                        }
                        i += 2;
                    }
                    b'"' => {
                        i += 1;
                        closed = true;
                        break;
                    }
                    b'\n' | b'\r' => {
                        return Err(CorePtxError::Malformed(
                            "unescaped newline inside string literal".into(),
                        ));
                    }
                    _ => i += 1,
                }
            }
            if !closed {
                return Err(CorePtxError::Malformed("unterminated string literal".into()));
            }
            tokens.push(PtxToken::StringLit);
            continue;
        }
        let punct = match b {
            b'(' => Some(PtxToken::LParen),
            b')' => Some(PtxToken::RParen),
            b'{' => Some(PtxToken::LBrace),
            b'}' => Some(PtxToken::RBrace),
            b'[' => Some(PtxToken::LBracket),
            b']' => Some(PtxToken::RBracket),
            b',' => Some(PtxToken::Comma),
            b';' => Some(PtxToken::Semi),
            _ => None,
        };
        if let Some(p) = punct {
            tokens.push(p);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace()
                || matches!(c, b'(' | b')' | b'{' | b'}' | b'[' | b']' | b',' | b';' | b'"')
                || (c == b'/' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'/' | b'*'))
            {
                break;
            }
            i += 1;
        }
        tokens.push(PtxToken::Word(text[start..i].to_string()));
    }
    Ok(tokens)
}

fn parse_version_token(ver_tok: &str) -> Result<(u32, u32), CorePtxError> {
    let Some((maj_s, min_s)) = ver_tok.split_once('.') else {
        return Err(CorePtxError::Malformed(format!("invalid .version token: {ver_tok:?}")));
    };
    if min_s.contains('.')
        || maj_s.is_empty()
        || min_s.is_empty()
        || !maj_s.bytes().all(|b| b.is_ascii_digit())
        || !min_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(CorePtxError::Malformed(format!("invalid .version token: {ver_tok:?}")));
    }
    let maj = maj_s
        .parse::<u32>()
        .map_err(|_| CorePtxError::Malformed(format!("invalid .version major: {maj_s:?}")))?;
    let min = min_s
        .parse::<u32>()
        .map_err(|_| CorePtxError::Malformed(format!("invalid .version minor: {min_s:?}")))?;
    Ok((maj, min))
}

fn is_valid_ptx_target_modifier(tok: &str) -> bool {
    matches!(tok, "texmode_independent" | "texmode_unified" | "debug" | "map_f64_to_f32")
}

/// Parse strictly ordered, unique top-level `.version`, `.target`, `.address_size` header
/// directives from NUL-terminated PTX bytes.
fn parse_header_tokens(tokens: &[PtxToken]) -> Result<CorePtxHeader, CorePtxError> {
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut version: Option<(u32, u32)> = None;
    let mut target: Option<String> = None;
    let mut address_size: Option<u32> = None;

    while i < tokens.len() {
        match &tokens[i] {
            PtxToken::LBrace => {
                depth += 1;
                i += 1;
            }
            PtxToken::RBrace => {
                depth = depth.checked_sub(1).ok_or_else(|| {
                    CorePtxError::Malformed("unmatched '}' in PTX stream".into())
                })?;
                i += 1;
            }
            PtxToken::Word(w) if w == ".version" => {
                if depth != 0 {
                    return Err(CorePtxError::Malformed(".version directive inside body".into()));
                }
                if version.is_some() {
                    return Err(CorePtxError::Malformed("duplicate .version directive".into()));
                }
                if target.is_some() || address_size.is_some() {
                    return Err(CorePtxError::Malformed(
                        ".version must precede .target and .address_size".into(),
                    ));
                }
                let Some(PtxToken::Word(ver_tok)) = tokens.get(i + 1) else {
                    return Err(CorePtxError::Malformed("malformed .version directive".into()));
                };
                let parsed = parse_version_token(ver_tok)?;
                // Next token after `.version X.Y` must start a directive (`.target`, etc.), not a dangling token.
                if let Some(next) = tokens.get(i + 2)
                    && !matches!(next, PtxToken::Word(nw) if nw.starts_with('.'))
                {
                    return Err(CorePtxError::Malformed(format!(
                        "unexpected trailing token after .version: {next:?}"
                    )));
                }
                version = Some(parsed);
                i += 2;
            }
            PtxToken::Word(w) if w == ".target" => {
                if depth != 0 {
                    return Err(CorePtxError::Malformed(".target directive inside body".into()));
                }
                if target.is_some() {
                    return Err(CorePtxError::Malformed("duplicate .target directive".into()));
                }
                if version.is_none() || address_size.is_some() {
                    return Err(CorePtxError::Malformed(
                        ".target must follow .version and precede .address_size".into(),
                    ));
                }
                let Some(PtxToken::Word(arch)) = tokens.get(i + 1) else {
                    return Err(CorePtxError::Malformed("malformed .target directive".into()));
                };
                if arch.is_empty()
                    || !arch.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    return Err(CorePtxError::Malformed(format!("invalid .target token: {arch:?}")));
                }
                let mut next_idx = i + 2;
                while matches!(tokens.get(next_idx), Some(PtxToken::Comma)) {
                    // Reject dangling commas and unknown/second target architectures.
                    let Some(PtxToken::Word(modifier)) = tokens.get(next_idx + 1) else {
                        return Err(CorePtxError::Malformed(
                            "dangling comma in .target directive".into(),
                        ));
                    };
                    if !is_valid_ptx_target_modifier(modifier) {
                        return Err(CorePtxError::Malformed(format!(
                            "unexpected .target modifier: {modifier:?}"
                        )));
                    }
                    next_idx += 2;
                }
                if let Some(after) = tokens.get(next_idx)
                    && !matches!(after, PtxToken::Word(nw) if nw.starts_with('.'))
                {
                    return Err(CorePtxError::Malformed(format!(
                        "unexpected trailing token after .target: {after:?}"
                    )));
                }
                target = Some(arch.clone());
                i = next_idx;
            }
            PtxToken::Word(w) if w == ".address_size" => {
                if depth != 0 {
                    return Err(CorePtxError::Malformed(
                        ".address_size directive inside body".into(),
                    ));
                }
                if address_size.is_some() {
                    return Err(CorePtxError::Malformed("duplicate .address_size directive".into()));
                }
                if version.is_none() || target.is_none() {
                    return Err(CorePtxError::Malformed(
                        ".address_size must follow .version and .target".into(),
                    ));
                }
                let Some(PtxToken::Word(bits_tok)) = tokens.get(i + 1) else {
                    return Err(CorePtxError::Malformed(
                        "malformed .address_size directive".into(),
                    ));
                };
                if !bits_tok.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(CorePtxError::Malformed(format!(
                        "invalid .address_size: {bits_tok:?}"
                    )));
                }
                let bits = bits_tok.parse::<u32>().map_err(|_| {
                    CorePtxError::Malformed(format!("invalid .address_size: {bits_tok:?}"))
                })?;
                if let Some(after) = tokens.get(i + 2)
                    && !matches!(after, PtxToken::Word(nw) if nw.starts_with('.'))
                {
                    return Err(CorePtxError::Malformed(format!(
                        "unexpected trailing token after .address_size: {after:?}"
                    )));
                }
                address_size = Some(bits);
                i += 2;
            }
            PtxToken::Word(w) if depth == 0 && (w == ".entry" || w == ".func") => {
                if version.is_none() || target.is_none() || address_size.is_none() {
                    return Err(CorePtxError::Malformed(
                        "PTX header (.version/.target/.address_size) must precede .entry/.func"
                            .into(),
                    ));
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    if depth != 0 {
        return Err(CorePtxError::Malformed("unclosed '{' in PTX stream".into()));
    }
    let version =
        version.ok_or_else(|| CorePtxError::Malformed("missing .version directive".into()))?;
    let target =
        target.ok_or_else(|| CorePtxError::Malformed("missing .target directive".into()))?;
    let address_size = address_size
        .ok_or_else(|| CorePtxError::Malformed("missing .address_size directive".into()))?;
    if address_size != 64 {
        return Err(CorePtxError::Malformed(format!(
            "unsupported .address_size {address_size} (expected 64)"
        )));
    }
    Ok(CorePtxHeader { version, target, address_size })
}

fn decode_ptx_tokens(ptx_bytes: &[u8]) -> Result<Vec<PtxToken>, CorePtxError> {
    if ptx_bytes.len() < 2 {
        return Err(CorePtxError::Malformed("empty PTX image".into()));
    }
    if ptx_bytes.last() != Some(&0) {
        return Err(CorePtxError::Malformed("PTX image missing terminal NUL".into()));
    }
    let body = &ptx_bytes[..ptx_bytes.len() - 1];
    if body.contains(&0) {
        return Err(CorePtxError::Malformed("PTX image contains interior NUL".into()));
    }
    let text = core::str::from_utf8(body)
        .map_err(|_| CorePtxError::Malformed("PTX image is not valid UTF-8".into()))?;
    tokenize_ptx(text)
}

/// Parse and validate only the top-level PTX header directives from NUL-terminated bytes.
#[allow(dead_code)]
pub fn parse_ptx_header_core(ptx_bytes: &[u8]) -> Result<CorePtxHeader, CorePtxError> {
    let tokens = decode_ptx_tokens(ptx_bytes)?;
    parse_header_tokens(&tokens)
}

/// Strictly validate NUL-terminated Fast PTX bytes against ordered unique headers, target suffix,
/// PTX ISA floor, real `.entry` parameter `(offset, size)` layout, live target instruction family
/// inside the named entry body, and (for production async-MMA shaders) `fence.proxy.async.shared::cta`.
pub fn validate_fast_ptx_core(
    ptx_bytes: &[u8],
    expected_target: &'static str,
    min_ptx_version: (u32, u32),
    expected_entry: &str,
    expected_param_layout: Option<&[(usize, usize)]>,
    require_async_proxy_fence: bool,
) -> Result<CorePtxHeader, CorePtxError> {
    let tokens = decode_ptx_tokens(ptx_bytes)?;
    let header = parse_header_tokens(&tokens)?;
    if header.target != expected_target {
        return Err(CorePtxError::TargetMismatch {
            actual: header.target,
            expected: expected_target,
        });
    }
    let meets_floor = header.version.0 > min_ptx_version.0
        || (header.version.0 == min_ptx_version.0 && header.version.1 >= min_ptx_version.1);
    if !meets_floor {
        return Err(CorePtxError::VersionBelowFloor {
            actual: header.version,
            required: min_ptx_version,
        });
    }
    let (layout, body_tokens) = entry::parse_entry_layout_and_body(&tokens, expected_entry)?;
    if let Some(expected_layout) = expected_param_layout
        && layout.as_slice() != expected_layout
    {
        return Err(CorePtxError::AbiMismatch(format!(
            "entry {expected_entry} param layout {layout:?} != expected {expected_layout:?}"
        )));
    }
    entry::verify_ptx_entry_body(
        expected_target,
        expected_entry,
        body_tokens,
        require_async_proxy_fence,
    )?;
    Ok(header)
}
