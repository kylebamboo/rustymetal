//! Pruned MTP draft LM head (`RMVF` frequency-table sidecar + one-time row gather without
//! re-quantising) for lossless speculative drafting.
//!
//! Target verification (`serve/radix/mtp_step.rs`) ALWAYS runs the full `head_linear()`;
//! [`PrunedDraftHead`] only narrows the MTP draft proposal projection `[1, D] -> [1, K_sub]`
//! on greedy, non-grammar (`DraftMaskPlan::Dormant` / `None`) steps, and remaps the subset
//! winner `j` back to `token_ids[j]` before returning `PickedDraft::Token`.
//!
//! Under active `DraftMaskPlan::Multiple` grammar steps or non-greedy/sampled requests
//! (`temperature > 0`), drafting MUST bypass [`PrunedDraftHead`] and score the full
//! `head_linear()` so lossless target verification is never biased.

use crate::grammar::DraftMaskPlan;
use crate::mtp::DraftSampling;
use crate::nn::{Linear, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Error, GgufWeight, MatmulImpl, Result};
use std::path::{Path, PathBuf};

/// Little-endian magic + version header of an `RMVF` vocabulary frequency sidecar (`8` bytes).
pub const RMVF_MAGIC: &[u8; 8] = b"RMVF\0\0\0\x01";
/// Fixed `RMVF` header length in bytes: magic (`8`) + `vocab_size` (`4`) + `tokenizer_sha256` (`32`) + `count` (`4`).
pub const RMVF_HEADER_BYTES: usize = 48;
/// Hard file-size ceiling for an `RMVF` sidecar (`16 MiB`).
pub const RMVF_MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Rows per frequency block (`64` token IDs per block).
pub const PRUNED_HEAD_BLOCK_SIZE: usize = 64;
/// Minimum allowed block count (`256 * 64 = 16,384` tokens).
pub const PRUNED_HEAD_MIN_BLOCKS: usize = 256;
/// Maximum allowed block count (`512 * 64 = 32,768` tokens).
pub const PRUNED_HEAD_MAX_BLOCKS: usize = 512;
/// Default block count used when `--pruned-draft-head auto` finds a valid frequency table.
pub const DEFAULT_AUTO_BLOCK_COUNT: usize = 512;
/// Default sidecar filename looked up inside `<model_dir>`.
pub const DEFAULT_PRUNED_HEAD_FILENAME: &str = "mtp_vocab_freq.bin";

/// `--pruned-draft-head <off|256|512|auto>` server configuration knob.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrunedDraftHeadMode {
    #[default]
    Off,
    Blocks256,
    Blocks512,
    Auto,
}

impl PrunedDraftHeadMode {
    /// Parse `"off"`, `"256"`, `"512"`, or `"auto"`.
    pub fn parse(val: &str) -> Result<Self> {
        match val {
            "off" => Ok(Self::Off),
            "256" => Ok(Self::Blocks256),
            "512" => Ok(Self::Blocks512),
            "auto" => Ok(Self::Auto),
            _ => Err(Error::InvalidArgument(format!(
                "serve: --pruned-draft-head must be off, 256, 512, or auto, got \"{val}\""
            ))),
        }
    }

    /// Canonical CLI/JSON string name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Blocks256 => "256",
            Self::Blocks512 => "512",
            Self::Auto => "auto",
        }
    }

    /// Whether pruned-draft-head loading is requested (`256`, `512`, or `auto`).
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Target block count (`256..=512`) when enabled, or `None` for `Off`.
    pub const fn block_count(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Blocks256 => Some(256),
            Self::Blocks512 => Some(512),
            Self::Auto => Some(DEFAULT_AUTO_BLOCK_COUNT),
        }
    }
}

/// How an MTP block should compute draft logits on a single step.
#[derive(Clone, Copy)]
pub(crate) enum DraftLogitsMode<'a> {
    /// Skip head projection completely (prefill/sync, `Forced`, or `DeadEnd`).
    Skip,
    /// Project full vocabulary through `head_proj.unwrap_or(model.head_linear())`.
    Full,
    /// Project narrowed `[1, K_sub]` subset through `PrunedDraftHead`.
    Pruned(&'a PrunedDraftHead),
}

/// Validated `RMVF` vocabulary-frequency sidecar table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmvfTable {
    pub vocab_size: u32,
    pub tokenizer_sha256: [u8; 32],
    pub token_ids: Vec<u32>,
}

/// Narrowed MTP draft LM head gathered once at load without re-quantising.
#[derive(Clone)]
pub struct PrunedDraftHead {
    pub block_size: usize,
    pub block_count: usize,
    pub token_ids: Vec<u32>,
    pub head: Linear,
}

/// Deterministic SHA-256 fingerprint of a loaded [`Tokenizer`]'s vocabulary table.
pub fn tokenizer_sha256(tok: &Tokenizer) -> [u8; 32] {
    let mut h = crate::sha256::Sha256::new();
    h.update_len_prefixed(b"rustymetal.rmvf.tokenizer.v1");
    let v = tok.vocab_size();
    h.update_u64_le(v as u64);
    for id in 0..v {
        match tok.id_to_token(id as u32) {
            Some(piece) => {
                h.update(&[1u8]);
                h.update_len_prefixed(piece.as_bytes());
            }
            None => {
                h.update(&[0u8]);
            }
        }
    }
    h.finalize()
}

/// Default sidecar path (`<model_dir>/mtp_vocab_freq.bin`) for a model directory or `.gguf` file.
pub fn default_table_path(model_path: Option<&Path>) -> PathBuf {
    match model_path {
        Some(p) if p.is_dir() => p.join(DEFAULT_PRUNED_HEAD_FILENAME),
        Some(p) => p
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join(DEFAULT_PRUNED_HEAD_FILENAME),
        None => PathBuf::from(DEFAULT_PRUNED_HEAD_FILENAME),
    }
}

/// Encode an `RMVF` v1 sidecar byte buffer (little-endian).
pub fn encode_rmvf(vocab_size: u32, tok_sha256: [u8; 32], token_ids: &[u32]) -> Vec<u8> {
    let count = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(RMVF_HEADER_BYTES + token_ids.len() * 4);
    out.extend_from_slice(RMVF_MAGIC);
    out.extend_from_slice(&vocab_size.to_le_bytes());
    out.extend_from_slice(&tok_sha256);
    out.extend_from_slice(&count.to_le_bytes());
    for &id in token_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

fn rmvf_mismatch(path: &Path, reason: impl std::fmt::Display) -> Error {
    Error::Format(format!(
        "mtp: pruned draft head table {} mismatch: {reason}",
        path.display()
    ))
}

/// Parse and validate an `RMVF` v1 byte buffer against `expected_vocab_size` and `expected_tok_sha256`.
pub fn parse_rmvf(
    path: &Path,
    bytes: &[u8],
    expected_vocab_size: usize,
    expected_tok_sha256: &[u8; 32],
) -> Result<RmvfTable> {
    if bytes.len() > RMVF_MAX_FILE_BYTES {
        return Err(rmvf_mismatch(
            path,
            format!("file size {} exceeds {} byte limit", bytes.len(), RMVF_MAX_FILE_BYTES),
        ));
    }
    if bytes.len() < RMVF_HEADER_BYTES {
        return Err(rmvf_mismatch(
            path,
            format!("header truncated ({} < {RMVF_HEADER_BYTES} bytes)", bytes.len()),
        ));
    }
    if &bytes[0..8] != RMVF_MAGIC {
        return Err(rmvf_mismatch(path, "invalid magic or unsupported version"));
    }
    let vocab_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if vocab_size as usize != expected_vocab_size {
        return Err(rmvf_mismatch(
            path,
            format!("vocab_size {vocab_size} != expected {expected_vocab_size}"),
        ));
    }
    let mut tok_sha = [0u8; 32];
    tok_sha.copy_from_slice(&bytes[12..44]);
    if &tok_sha != expected_tok_sha256 {
        return Err(rmvf_mismatch(path, "tokenizer_sha256 does not match loaded tokenizer"));
    }
    let count = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]) as usize;
    if count == 0 {
        return Err(rmvf_mismatch(path, "token_ids count is 0"));
    }
    if count > expected_vocab_size {
        return Err(rmvf_mismatch(
            path,
            format!("count {count} exceeds vocab_size {expected_vocab_size}"),
        ));
    }
    let expected_len = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(RMVF_HEADER_BYTES))
        .ok_or_else(|| rmvf_mismatch(path, "token_ids byte length overflow"))?;
    if bytes.len() != expected_len {
        return Err(rmvf_mismatch(
            path,
            format!("byte length {} != expected {expected_len} for count {count}", bytes.len()),
        ));
    }
    let mut seen = vec![false; expected_vocab_size];
    let mut token_ids = Vec::with_capacity(count);
    for &chunk in bytes[RMVF_HEADER_BYTES..].as_chunks::<4>().0 {
        let id = u32::from_le_bytes(chunk);
        let idx = id as usize;
        if idx >= expected_vocab_size {
            return Err(rmvf_mismatch(
                path,
                format!("token_id {id} >= vocab_size {expected_vocab_size}"),
            ));
        }
        if seen[idx] {
            return Err(rmvf_mismatch(path, format!("duplicate token_id {id}")));
        }
        seen[idx] = true;
        token_ids.push(id);
    }
    Ok(RmvfTable { vocab_size, tokenizer_sha256: tok_sha, token_ids })
}

fn read_rmvf_from_file(
    path: &Path,
    file: std::fs::File,
    expected_vocab_size: usize,
    expected_tok_sha256: &[u8; 32],
) -> Result<RmvfTable> {
    use std::io::Read;

    let meta = file
        .metadata()
        .map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(rmvf_mismatch(path, "expected a regular file"));
    }
    if meta.len() > RMVF_MAX_FILE_BYTES as u64 {
        return Err(rmvf_mismatch(
            path,
            format!("file size {} exceeds {} byte limit", meta.len(), RMVF_MAX_FILE_BYTES),
        ));
    }
    let cap = usize::try_from(meta.len().min(RMVF_MAX_FILE_BYTES as u64)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    file.take((RMVF_MAX_FILE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
    if bytes.len() > RMVF_MAX_FILE_BYTES {
        return Err(rmvf_mismatch(
            path,
            format!("file size {} exceeds {} byte limit", bytes.len(), RMVF_MAX_FILE_BYTES),
        ));
    }
    parse_rmvf(path, &bytes, expected_vocab_size, expected_tok_sha256)
}

/// Read an `RMVF` file from disk (enforcing regular-file check and `<= 16 MiB` bounded read) and validate it.
pub fn read_rmvf_file(
    path: &Path,
    expected_vocab_size: usize,
    expected_tok_sha256: &[u8; 32],
) -> Result<RmvfTable> {
    let file = std::fs::File::open(path)
        .map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
    read_rmvf_from_file(path, file, expected_vocab_size, expected_tok_sha256)
}

/// Select the base LM-head [`Linear`] used by `model`'s MTP head (falls back to `model.head_linear()`).
pub(crate) fn base_draft_head_linear(model: &LlamaModel) -> &Linear {
    match model.mtp_head() {
        Some(crate::mtp::MtpHeadRef::DeepSeek2(h)) => h
            .blocks
            .first()
            .and_then(|b| b.head_proj.as_ref())
            .unwrap_or_else(|| model.head_linear()),
        Some(crate::mtp::MtpHeadRef::Glm5(h)) => h
            .blocks
            .first()
            .and_then(|b| b.head_proj.as_ref())
            .unwrap_or_else(|| model.head_linear()),
        _ => model.head_linear(),
    }
}

fn linear_device(linear: &Linear) -> Device {
    match linear {
        Linear::Dense { w, .. } => w.device(),
        Linear::Quantized { wq, .. } => wq.device(),
        Linear::Gguf { w, .. } => w.device(),
    }
}

fn gather_bias(bias: Option<&Array>, idx: &Array) -> Result<Option<Array>> {
    match bias {
        Some(b) => Ok(Some(
            b.try_reshape(&[b.size(), 1])?
                .try_take_rows(idx)?
                .try_reshape(&[idx.size()])?,
        )),
        None => Ok(None),
    }
}

/// Gather `rows` out of `base_head` once without dequantising or re-quantising, evaluating the
/// gathered weight planes immediately so draft steps never re-run the gather.
fn gather_linear_rows(base_head: &Linear, token_ids: &[u32]) -> Result<Linear> {
    if token_ids.is_empty() {
        return Err(Error::InvalidArgument(
            "PrunedDraftHead requires at least 1 token id".into(),
        ));
    }
    let out_features = base_head.out_features();
    if let Some(&bad) = token_ids.iter().find(|&&id| id as usize >= out_features) {
        return Err(Error::InvalidArgument(format!(
            "PrunedDraftHead token_id {bad} >= head out_features {out_features}"
        )));
    }
    let dev = linear_device(base_head);
    let idx = Array::from_indices(token_ids, &[token_ids.len()], dev)?;
    let gathered = match base_head {
        Linear::Dense { w, bias } => {
            let w_sub = w.try_take_rows(&idx)?;
            let b_sub = gather_bias(bias.as_ref(), &idx)?;
            let mut roots: Vec<&Array> = vec![&w_sub];
            if let Some(ref b) = b_sub {
                roots.push(b);
            }
            crate::eval(&roots)?;
            Linear::Dense { w: w_sub, bias: b_sub }
        }
        Linear::Quantized { wq, scales, biases, group, bits, bias } => {
            let wq_sub = wq.try_take_rows(&idx)?;
            let s_sub = scales.try_take_rows(&idx)?;
            let bi_sub = biases.try_take_rows(&idx)?;
            let b_sub = gather_bias(bias.as_ref(), &idx)?;
            let mut roots: Vec<&Array> = vec![&wq_sub, &s_sub, &bi_sub];
            if let Some(ref b) = b_sub {
                roots.push(b);
            }
            crate::eval(&roots)?;
            Linear::Quantized {
                wq: wq_sub,
                scales: s_sub,
                biases: bi_sub,
                group: *group,
                bits: *bits,
                bias: b_sub,
            }
        }
        Linear::Gguf { w, bias } => {
            let w_sub: GgufWeight = w.try_take_rows(&idx)?;
            let b_sub = gather_bias(bias.as_ref(), &idx)?;
            let mut roots: Vec<&Array> = w_sub.distinct_planes();
            if let Some(ref b) = b_sub {
                roots.push(b);
            }
            crate::eval(&roots)?;
            Linear::Gguf { w: w_sub, bias: b_sub }
        }
    };
    Ok(gathered)
}

impl PrunedDraftHead {
    /// Gather the top `min(token_ids.len(), block_count * 64)` rows of `base_head` once without
    /// re-quantising. `block_count` must be in `256..=512`.
    pub fn from_linear(base_head: &Linear, block_count: usize, token_ids: &[u32]) -> Result<Self> {
        if !(PRUNED_HEAD_MIN_BLOCKS..=PRUNED_HEAD_MAX_BLOCKS).contains(&block_count) {
            return Err(Error::InvalidArgument(format!(
                "PrunedDraftHead block_count {block_count} outside [{PRUNED_HEAD_MIN_BLOCKS}..={PRUNED_HEAD_MAX_BLOCKS}]"
            )));
        }
        let take = token_ids
            .len()
            .min(block_count.saturating_mul(PRUNED_HEAD_BLOCK_SIZE));
        let selected = token_ids[..take].to_vec();
        let head = gather_linear_rows(base_head, &selected)?;
        Ok(Self {
            block_size: PRUNED_HEAD_BLOCK_SIZE,
            block_count,
            token_ids: selected,
            head,
        })
    }

    /// Load and validate an `RMVF` table according to `mode`, gathering `base_head` once at load.
    ///
    /// Returns `(Some(head), None)` on success, `(None, None)` when `mode == Off`, and
    /// `(None, Some(warning))` when `mode == Auto` and the frequency table is missing.
    pub fn load_for_linear(
        mode: PrunedDraftHeadMode,
        table_override: Option<&Path>,
        model_path: Option<&Path>,
        base_head: &Linear,
        expected_vocab_size: usize,
        expected_tok_sha256: &[u8; 32],
    ) -> Result<(Option<Self>, Option<String>)> {
        let Some(block_count) = mode.block_count() else {
            return Ok((None, None));
        };
        let path = table_override
            .map(Path::to_path_buf)
            .unwrap_or_else(|| default_table_path(model_path));
        match std::fs::File::open(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match mode {
                PrunedDraftHeadMode::Blocks256 | PrunedDraftHeadMode::Blocks512 => {
                    Err(Error::Io(format!(
                        "mtp: --pruned-draft-head {} requires frequency table {} (missing)",
                        mode.as_str(),
                        path.display()
                    )))
                }
                PrunedDraftHeadMode::Auto => Ok((
                    None,
                    Some(format!(
                        "mtp: warning: frequency table {} missing; falling back to full lm_head",
                        path.display()
                    )),
                )),
                PrunedDraftHeadMode::Off => Ok((None, None)),
            },
            Err(e) => Err(Error::Io(format!("read {}: {e}", path.display()))),
            Ok(file) => {
                let table = read_rmvf_from_file(&path, file, expected_vocab_size, expected_tok_sha256)?;
                let pruned = Self::from_linear(base_head, block_count, &table.token_ids)?;
                Ok((Some(pruned), None))
            }
        }
    }

    /// Load and validate an `RMVF` table for `model` + `tok`.
    ///
    /// When `model` has no MTP head loaded, the table is still validated (failing closed on
    /// missing explicit table or bad `RMVF`), and `None` is returned without gathering weights.
    pub fn load_for_model(
        mode: PrunedDraftHeadMode,
        table_override: Option<&Path>,
        model_path: Option<&Path>,
        model: &LlamaModel,
        tok: &Tokenizer,
    ) -> Result<(Option<Self>, Option<String>)> {
        let Some(block_count) = mode.block_count() else {
            return Ok((None, None));
        };
        let path = table_override
            .map(Path::to_path_buf)
            .unwrap_or_else(|| default_table_path(model_path.or(model.source_dir.as_deref())));
        let tok_sha = tokenizer_sha256(tok);
        let expected_vocab = model.config.vocab_size;
        match std::fs::File::open(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match mode {
                PrunedDraftHeadMode::Blocks256 | PrunedDraftHeadMode::Blocks512 => {
                    Err(Error::Io(format!(
                        "mtp: --pruned-draft-head {} requires frequency table {} (missing)",
                        mode.as_str(),
                        path.display()
                    )))
                }
                PrunedDraftHeadMode::Auto => Ok((
                    None,
                    Some(format!(
                        "mtp: warning: frequency table {} missing; falling back to full lm_head",
                        path.display()
                    )),
                )),
                PrunedDraftHeadMode::Off => Ok((None, None)),
            },
            Err(e) => Err(Error::Io(format!("read {}: {e}", path.display()))),
            Ok(file) => {
                let table = read_rmvf_from_file(&path, file, expected_vocab, &tok_sha)?;
                if model.mtp_head().is_none() {
                    return Ok((None, None));
                }
                let base_head = base_draft_head_linear(model);
                let pruned = Self::from_linear(base_head, block_count, &table.token_ids)?;
                Ok((Some(pruned), None))
            }
        }
    }

    pub(super) fn weight_arrays(&self, arrays: &mut Vec<Array>) {
        super::lin_arrays(&self.head, arrays);
    }

    /// Project hidden states `[..., D]` -> `[..., K_sub]`.
    pub fn forward_with(&self, x: &Array, mm: MatmulImpl) -> Result<Array> {
        self.head.forward_with(x, mm)
    }

    /// Remap a subset argmax index `j` (`0..token_ids.len()`) back to its full-vocabulary token ID.
    pub fn remap_token(&self, subset_idx: u32) -> Result<u32> {
        self.token_ids
            .get(subset_idx as usize)
            .copied()
            .ok_or_else(|| {
                Error::Internal(format!(
                    "PrunedDraftHead subset index {subset_idx} out of range (len {})",
                    self.token_ids.len()
                ))
            })
    }

    /// Whether drafting MUST bypass [`PrunedDraftHead`] to full `head_linear()` on this step.
    ///
    /// Tie-breaker (`FP > Surface > Perf`): bypass on BOTH active `DraftMaskPlan::Multiple`
    /// grammar steps AND non-greedy/sampled requests (`temperature > 0` or non-finite).
    pub fn should_bypass(
        sampling: Option<&DraftSampling<'_>>,
        grammar_plan: Option<DraftMaskPlan>,
    ) -> bool {
        let sampled = sampling
            .is_some_and(|ds| ds.params.temperature > 0.0 || !ds.params.temperature.is_finite());
        sampled || matches!(grammar_plan, Some(DraftMaskPlan::Multiple))
    }

    /// Whether a serving request with `temperature` must bypass [`PrunedDraftHead`] to full `head_linear()`.
    #[inline]
    pub fn should_bypass_temperature(temperature: f32) -> bool {
        temperature > 0.0 || !temperature.is_finite()
    }
}

#[cfg(test)]
mod tests;
