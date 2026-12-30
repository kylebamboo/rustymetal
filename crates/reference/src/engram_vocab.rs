//! Canonical Engram keys and exact, raw-ID-indexed compressed vocabulary tables.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

pub use crate::unicode_nfkc_tables::UNICODE_VERSION;
use crate::unicode_nfkc_tables::{
    CANON_DECOMP, CCC_RANGES, COMPAT_DECOMP_1, COMPAT_DECOMP_N, COMPAT_POOL, LOWERCASE_15_1_RUNS,
    MN_RANGES,
};

pub const DEEPSEEK41_RAW_VOCAB_SIZE: usize = 129_280;
pub const DEEPSEEK41_COMPRESSED_VOCAB_SIZE: usize = 99_092;
pub const SPACE_SENTINEL: char = '\u{E000}';
pub const DEAD_TOKEN_ID: i32 = -1;
pub const MAX_VOCAB: usize = 1 << 24;
pub const DEFAULT_MAX_RETAINED_KEY_BYTES: usize = 64 * 1024 * 1024;

// Hangul syllable decomposition (UAX #15, §3.12).
const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_L_COUNT: u32 = 19;
const HANGUL_V_COUNT: u32 = 21;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = HANGUL_V_COUNT * HANGUL_T_COUNT;
const HANGUL_S_COUNT: u32 = HANGUL_L_COUNT * HANGUL_N_COUNT;

pub fn is_mark_nonspacing_mn(c: char) -> bool {
    let cp = u32::from(c);
    let idx = MN_RANGES.partition_point(|&(_, hi)| hi < cp);
    MN_RANGES.get(idx).is_some_and(|&(lo, _)| lo <= cp)
}

pub fn is_unicode_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}' | ' ' | '\u{0085}' | '\u{00A0}' | '\u{1680}'
            | '\u{2000}'..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}'
            | '\u{205F}' | '\u{3000}'
    )
}

fn combining_class(cp: u32) -> u8 {
    let idx = CCC_RANGES.partition_point(|&(_, hi, _)| hi < cp);
    CCC_RANGES
        .get(idx)
        .filter(|&&(lo, _, _)| lo <= cp)
        .map_or(0, |&(_, _, ccc)| ccc)
}

fn decompose(cp: u32, out: &mut Vec<u32>) {
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&cp) {
        let idx = cp - HANGUL_S_BASE;
        out.push(HANGUL_L_BASE + idx / HANGUL_N_COUNT);
        out.push(HANGUL_V_BASE + idx % HANGUL_N_COUNT / HANGUL_T_COUNT);
        let trailing = idx % HANGUL_T_COUNT;
        if trailing != 0 {
            out.push(HANGUL_T_BASE + trailing);
        }
    } else if let Ok(idx) = CANON_DECOMP.binary_search_by_key(&cp, |&(src, _, _)| src) {
        let (_, first, second) = CANON_DECOMP[idx];
        decompose(first, out);
        if second != 0 {
            decompose(second, out);
        }
    } else if let Ok(idx) = COMPAT_DECOMP_1.binary_search_by_key(&cp, |&(src, _)| src) {
        decompose(COMPAT_DECOMP_1[idx].1, out);
    } else if let Ok(idx) = COMPAT_DECOMP_N.binary_search_by_key(&cp, |&(src, _, _)| src) {
        let (_, offset, len) = COMPAT_DECOMP_N[idx];
        let start = usize::from(offset);
        for &target in &COMPAT_POOL[start..start + usize::from(len)] {
            decompose(target, out);
        }
    } else {
        out.push(cp);
    }
}

/// NFKD is canonically ordered NFD of NFKC, covering the first two Engram stages.
pub fn normalize_nfkd_15_1(text: &str) -> String {
    if text.is_ascii() {
        return text.to_owned();
    }
    let mut codepoints = Vec::new();
    for c in text.chars() {
        decompose(u32::from(c), &mut codepoints);
    }
    for run in codepoints.split_mut(|&cp| combining_class(cp) == 0) {
        if run.len() > 1 {
            run.sort_by_cached_key(|&cp| combining_class(cp));
        }
    }
    // The input and all generator-emitted and algorithmic targets are Unicode scalars.
    codepoints.into_iter().filter_map(char::from_u32).collect()
}

/// Append the Unicode 15.1.0 unconditional lowercase mapping for one scalar.
pub fn lowercase_15_1_char(c: char, out: &mut String) {
    if c.is_ascii() {
        out.push(c.to_ascii_lowercase());
        return;
    }
    if c == '\u{0130}' {
        out.push_str("i\u{0307}");
        return;
    }
    let cp = u32::from(c);
    let idx = LOWERCASE_15_1_RUNS.partition_point(|&(_, hi, _, _)| hi < cp);
    if let Some(&(lo, _, step, delta)) = LOWERCASE_15_1_RUNS.get(idx)
        && cp >= lo
        && (cp - lo).is_multiple_of(u32::from(step))
        && let Some(lower) = char::from_u32(cp.wrapping_add_signed(delta))
    {
        out.push(lower);
    } else {
        out.push(c);
    }
}

/// Normalize a decoded piece before applying the empty-result fallback.
pub fn normalize_engram_text(text: &str) -> String {
    let mut out = String::new();
    let mut previous_ascii_space = false;
    for c in normalize_nfkd_15_1(text)
        .chars()
        .filter(|&c| !is_mark_nonspacing_mn(c))
    {
        let space = matches!(c, ' ' | '\t' | '\r' | '\n');
        if space {
            if !previous_ascii_space {
                out.push(' ');
            }
        } else {
            lowercase_15_1_char(c, &mut out);
        }
        previous_ascii_space = space;
    }
    if out == " " {
        out.clear();
        out.push(SPACE_SENTINEL);
    }
    out.trim_matches(is_unicode_whitespace)
        .replace(SPACE_SENTINEL, " ")
}

pub fn canonical_engram_key<'a>(raw_piece: &'a str, decoded_text: &'a str) -> Cow<'a, str> {
    if decoded_text.contains('\u{FFFD}') {
        return Cow::Borrowed(raw_piece);
    }
    let normalized = normalize_engram_text(decoded_text);
    if normalized.is_empty() {
        Cow::Borrowed(decoded_text)
    } else {
        Cow::Owned(normalized)
    }
}

/// Raw-ID-indexed table with a declared compressed size that survives masking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTokenMap {
    table: Arc<[i32]>,
    compressed_vocab_size: usize,
}

impl CompressedTokenMap {
    pub fn table(&self) -> &[i32] {
        &self.table
    }

    pub fn table_arc(&self) -> &Arc<[i32]> {
        &self.table
    }

    pub fn raw_vocab_size(&self) -> usize {
        self.table.len()
    }

    pub fn compressed_vocab_size(&self) -> usize {
        self.compressed_vocab_size
    }

    pub fn lookup(&self, raw_id: u32) -> Option<i32> {
        self.table.get(raw_id as usize).copied()
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        self.table.iter().flat_map(|id| id.to_le_bytes()).collect()
    }

    pub fn from_decoded_entries(entries: &[Option<(&str, &str)>]) -> Result<Self, String> {
        Self::from_decoded_entries_with_key_budget(entries, DEFAULT_MAX_RETAINED_KEY_BYTES)
    }

    pub fn from_decoded_entries_with_key_budget(
        entries: &[Option<(&str, &str)>],
        max_retained_key_bytes: usize,
    ) -> Result<Self, String> {
        Self::try_from_decoded_entries(
            entries.iter().copied().map(Ok),
            max_retained_key_bytes,
            |err| err,
        )
    }

    /// Intern a stream in raw-ID order so callers can decode and release one piece at a time.
    pub fn try_from_decoded_entries<'a, T: AsRef<str>, E>(
        entries: impl ExactSizeIterator<Item = Result<Option<(&'a str, T)>, E>>,
        max_retained_key_bytes: usize,
        map_error: impl Fn(String) -> E,
    ) -> Result<Self, E> {
        validate_raw_size(entries.len()).map_err(&map_error)?;
        let mut table = Vec::with_capacity(entries.len());
        let mut key_to_id = HashMap::<String, i32>::new();
        let mut retained_bytes = 0usize;
        for entry in entries {
            let Some((raw_piece, decoded)) = entry? else {
                table.push(DEAD_TOKEN_ID);
                continue;
            };
            let key = canonical_engram_key(raw_piece, decoded.as_ref());
            let id = if let Some(&id) = key_to_id.get(key.as_ref()) {
                id
            } else {
                retained_bytes = retained_bytes
                    .checked_add(key.len())
                    .filter(|&bytes| bytes <= max_retained_key_bytes)
                    .ok_or_else(|| map_error("Engram retained-key byte budget exceeded".into()))?;
                let id = key_to_id.len() as i32;
                key_to_id.insert(key.into_owned(), id);
                id
            };
            table.push(id);
        }
        let compressed_vocab_size = key_to_id.len();
        if compressed_vocab_size == 0 {
            return Err(map_error("Engram token map has no live entries".into()));
        }
        Ok(Self {
            table: table.into(),
            compressed_vocab_size,
        })
    }

    /// Check the compressed pad ID used by the Engram history latch.
    pub fn validate_pad_token_id(&self, pad_token_id: u32) -> Result<(), String> {
        validate_pad(&self.table, pad_token_id)
    }

    pub fn with_dead_token_ids(
        &self,
        dead_raw_ids: &[u32],
        pad_token_id: u32,
    ) -> Result<Self, String> {
        self.validate_pad_token_id(pad_token_id)?;
        if dead_raw_ids.contains(&pad_token_id) {
            return Err(format!(
                "Engram pad token id {pad_token_id} cannot be masked"
            ));
        }
        for &id in dead_raw_ids {
            if id as usize >= self.raw_vocab_size() {
                return Err(format!("Engram dead raw token id {id} is out of range"));
            }
        }
        let mut table = self.table.to_vec();
        for &id in dead_raw_ids {
            table[id as usize] = DEAD_TOKEN_ID;
        }
        Ok(Self {
            table: table.into(),
            compressed_vocab_size: self.compressed_vocab_size,
        })
    }
}

fn validate_raw_size(size: usize) -> Result<(), String> {
    if !(1..=MAX_VOCAB).contains(&size) {
        return Err(format!(
            "Engram raw vocabulary size {size} outside 1..={MAX_VOCAB}"
        ));
    }
    Ok(())
}

fn validate_pad(table: &[i32], pad_token_id: u32) -> Result<(), String> {
    match table.get(pad_token_id as usize) {
        Some(&id) if id >= 0 => Ok(()),
        Some(_) => Err(format!(
            "Engram pad token id {pad_token_id} resolves to a dead token"
        )),
        None => Err(format!(
            "Engram pad token id {pad_token_id} is out of range"
        )),
    }
}

/// Validate a baked table against declared sizes, including tables with masked IDs.
pub fn validate_prebaked_token_map(
    raw_table: &[i32],
    expected_raw_vocab_size: usize,
    expected_compressed_vocab_size: usize,
    pad_token_id: Option<u32>,
) -> Result<CompressedTokenMap, String> {
    validate_raw_size(expected_raw_vocab_size)?;
    if !(1..=i32::MAX as usize).contains(&expected_compressed_vocab_size) {
        return Err(format!(
            "Engram compressed vocabulary size {expected_compressed_vocab_size} outside 1..=i32::MAX"
        ));
    }
    if raw_table.len() != expected_raw_vocab_size {
        return Err(format!(
            "Engram raw vocabulary size {}, expected {expected_raw_vocab_size}",
            raw_table.len()
        ));
    }
    for (raw_id, &id) in raw_table.iter().enumerate() {
        if id < DEAD_TOKEN_ID || id >= expected_compressed_vocab_size as i32 {
            return Err(format!(
                "Engram compressed token id {id} at raw id {raw_id} is out of range"
            ));
        }
    }
    if let Some(pad) = pad_token_id {
        validate_pad(raw_table, pad)?;
    }
    Ok(CompressedTokenMap {
        table: Arc::from(raw_table),
        compressed_vocab_size: expected_compressed_vocab_size,
    })
}
