//! `RMTCACHE` v1 sparse top-64 + explicit-tail teacher cache (`approved-spec.md` §1, §3.3, §6;
//! `docs/FP_CONTRACT_EXTENT.md` §2, §6).
//!
//! Layout (`392 B/tok`, 8-byte aligned, little-endian):
//! - `160 B` header: magic `b"RMTCACHE"`, `ver=1`, `k_top=64`, `rec_bytes=392`, `vocab_size`,
//!   `flags` (bit0 = `exact`), `reserved=0`, `seq_len: u64`, `sup_len: u64`, `core_fp[32]`,
//!   `doc_sha256[32]`, `tok_sha256[32]`, `reserved_tail[16]`.
//! - `tokens: [u32; seq_len]` padded to 8 B
//! - `sup_pos: [u32; sup_len]` (strictly ascending `< seq_len`) padded to 8 B
//! - `records: [RmtcRecord; sup_len]` (`top_ids: [u32; 64]`, `top_logprobs: [u16; 64]` LE f16 `<= 0`,
//!   `logsumexp: f32`, `log_p_tail: f32`)
//! - `32 B` trailing SHA-256 over all preceding bytes.

use super::staging::atomic_write_file;
use super::{open_nofollow_regular, validate_safe_rel_name};
use crate::sha256::Sha256;
use crate::{Array, Dtype, Error, Result};
use reference::fp::{f16_to_f32, f32_to_f16};
use reference::rope::{exp_f64, ln_f64};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::Path;

pub const RMTC_MAGIC: &[u8; 8] = b"RMTCACHE";
pub const RMTC_VERSION: u32 = 1;
pub const RMTC_K_TOP: usize = 64;
pub const RMTC_REC_BYTES: usize = 392;
pub const RMTC_HEADER_BYTES: usize = 160;
pub const RMTC_FLAG_EXACT: u32 = 1;

/// One `392 B` sparse teacher log-probability record (`K = 64` + explicit tail).
#[derive(Clone, Debug, PartialEq)]
pub struct RmtcRecord {
    /// Top-64 token IDs (unique, `< vocab_size`, descending prob / ascending ID tie order).
    pub top_ids: [u32; RMTC_K_TOP],
    /// Stored IEEE `f16` RNE log-probabilities (`<= 0.0`, finite).
    pub top_logprobs_f16: [u16; RMTC_K_TOP],
    /// Full-vocab `F32` `logsumexp` of the teacher head logits.
    pub logsumexp: f32,
    /// Host T0 `f64`-derived tail log-probability (`-inf` or `<= 0.0`, zero epsilon).
    pub log_p_tail: f32,
}

/// Validated `RMTCACHE` v1 header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmtcHeader {
    pub vocab_size: u32,
    pub flags: u32,
    pub seq_len: u64,
    pub sup_len: u64,
    pub core_fp: [u8; 32],
    pub doc_sha256: [u8; 32],
    pub tok_sha256: [u8; 32],
}

/// Complete validated `RMTCACHE` v1 file payload.
#[derive(Clone, Debug, PartialEq)]
pub struct RmtcFile {
    pub header: RmtcHeader,
    pub tokens: Vec<u32>,
    pub sup_pos: Vec<u32>,
    pub records: Vec<RmtcRecord>,
    pub file_sha256: [u8; 32],
}

fn corrupt_cache(path: &Path, reason: impl AsRef<str>) -> Error {
    Error::Format(format!(
        "extent: REFUSED: corrupt teacher cache '{}': {}",
        path.display(),
        reason.as_ref()
    ))
}

/// Parse a 64-char lowercase hex SHA-256 into `[u8; 32]`.
pub fn parse_sha256_bytes(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 {
        return Err(Error::InvalidArgument(format!("invalid sha256 hex length {}", hex.len())));
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(Error::InvalidArgument(format!("non-lowercase-hex byte 0x{b:02x}"))),
    }
}

/// Compute `log_p_tail: f32` on host in T0 `f64` from the **stored** `f16` log-probs in ascending
/// token-ID order (`docs/FP_CONTRACT_EXTENT.md` §2). Zero epsilon in the simplex.
pub fn compute_log_p_tail_t0(
    top_ids: &[u32; RMTC_K_TOP],
    top_logprobs_f16: &[u16; RMTC_K_TOP],
    vocab_size: u32,
) -> Result<f32> {
    let mut pairs: [(u32, u16); RMTC_K_TOP] = [(0, 0); RMTC_K_TOP];
    for i in 0..RMTC_K_TOP {
        let id = top_ids[i];
        if id >= vocab_size {
            return Err(Error::InvalidArgument(
                "extent cache-teacher: duplicate or out-of-range teacher token id".into(),
            ));
        }
        pairs[i] = (id, top_logprobs_f16[i]);
    }
    pairs.sort_unstable_by_key(|&(id, _)| id);
    for w in pairs.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(Error::InvalidArgument(
                "extent cache-teacher: duplicate or out-of-range teacher token id".into(),
            ));
        }
    }
    let mut sum64 = 0.0_f64;
    for &(_, lp_bits) in &pairs {
        let lp = f16_to_f32(lp_bits);
        if !lp.is_finite() || lp > 0.0 {
            return Err(Error::InvalidArgument(
                "extent cache-teacher: non-finite top-64 mass".into(),
            ));
        }
        let p = exp_f64(f64::from(lp));
        if !p.is_finite() || p < 0.0 {
            return Err(Error::InvalidArgument(
                "extent cache-teacher: non-finite top-64 mass".into(),
            ));
        }
        sum64 += p;
    }
    if !sum64.is_finite() {
        return Err(Error::InvalidArgument(
            "extent cache-teacher: non-finite top-64 mass".into(),
        ));
    }
    let p_tail = if sum64 >= 1.0 { 0.0 } else { 1.0 - sum64 };
    if p_tail <= 0.0 {
        Ok(f32::NEG_INFINITY)
    } else {
        let lp_tail = ln_f64(p_tail) as f32;
        if lp_tail.is_nan() || lp_tail > 0.0 {
            return Err(Error::InvalidArgument(
                "extent cache-teacher: non-finite top-64 mass".into(),
            ));
        }
        Ok(lp_tail)
    }
}

/// Build `RmtcRecord`s from `F32` teacher logits `[N, V]` under `ExecMode::Exact` (chunked at
/// `LOSS_CHUNK_ROWS = 128`, T2 `log_softmax` + `logsumexp` -> exact `moe_topk` selection order
/// for arbitrary `V >= 64` -> stored LE `f16` RNE -> host T0 `log_p_tail`).
pub fn build_rmtc_records_from_logits(logits: &Array, vocab_size: u32) -> Result<Vec<RmtcRecord>> {
    let &[n, v] = logits.shape() else {
        return Err(Error::InvalidArgument(format!(
            "RMTCACHE expects 2-D logits [N, V], got {:?}",
            logits.shape()
        )));
    };
    if v != vocab_size as usize || v < RMTC_K_TOP {
        return Err(Error::InvalidArgument(format!(
            "RMTCACHE requires vocab_size >= {RMTC_K_TOP} matching logits dim {v} (got {vocab_size})"
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let chunk_rows = super::loss::LOSS_CHUNK_ROWS;
    let mut records = Vec::with_capacity(n);
    let mut id_scratch: Vec<u32> = Vec::with_capacity(v);
    for lo in (0..n).step_by(chunk_rows) {
        let hi = (lo + chunk_rows).min(n);
        let z_slice = if lo == 0 && hi == n {
            logits.clone()
        } else {
            logits.try_slice(0, lo, hi)?
        };
        let z = if z_slice.dtype() == Dtype::F32 {
            z_slice
        } else {
            z_slice.try_astype(Dtype::F32)?
        };
        let lse_arr = z.try_logsumexp(-1)?;
        let log_probs = z.try_log_softmax(-1)?;
        crate::eval(&[&lse_arr, &log_probs])?;

        let lse_vec = lse_arr.to_vec()?;
        let lp_all = log_probs.to_vec()?;
        for (row_idx, &lse) in lse_vec.iter().enumerate().take(hi - lo) {
            if !lse.is_finite() {
                return Err(Error::InvalidArgument(
                    "extent cache-teacher: non-finite top-64 mass".into(),
                ));
            }
            let row = &lp_all[row_idx * v..(row_idx + 1) * v];
            id_scratch.clear();
            id_scratch.extend(0..v as u32);
            let cmp = |a: &u32, b: &u32| {
                let ka = reference::moe::desc_key(row[*a as usize]);
                let kb = reference::moe::desc_key(row[*b as usize]);
                ka.cmp(&kb).then_with(|| a.cmp(b))
            };
            if RMTC_K_TOP < v {
                id_scratch.select_nth_unstable_by(RMTC_K_TOP, cmp);
                id_scratch.truncate(RMTC_K_TOP);
            }
            id_scratch.sort_unstable();
            let mut top_ids = [0u32; RMTC_K_TOP];
            let mut top_logprobs_f16 = [0u16; RMTC_K_TOP];
            for (j, &id) in id_scratch.iter().enumerate() {
                let lp = row[id as usize];
                if !lp.is_finite() || lp > 0.0 {
                    return Err(Error::InvalidArgument(
                        "extent cache-teacher: non-finite top-64 mass".into(),
                    ));
                }
                top_ids[j] = id;
                top_logprobs_f16[j] = f32_to_f16(lp);
            }
            let log_p_tail = compute_log_p_tail_t0(&top_ids, &top_logprobs_f16, vocab_size)?;
            records.push(RmtcRecord {
                top_ids,
                top_logprobs_f16,
                logsumexp: lse,
                log_p_tail,
            });
        }
    }
    Ok(records)
}

/// Exact checked-math expected file length of an `RMTCACHE` v1 file.
pub fn expected_rmtc_file_len(seq_len: u64, sup_len: u64) -> Option<u64> {
    let tok_bytes = seq_len.checked_mul(4)?.checked_next_multiple_of(8)?;
    let sup_bytes = sup_len.checked_mul(4)?.checked_next_multiple_of(8)?;
    let rec_bytes = sup_len.checked_mul(RMTC_REC_BYTES as u64)?;
    (RMTC_HEADER_BYTES as u64)
        .checked_add(tok_bytes)?
        .checked_add(sup_bytes)?
        .checked_add(rec_bytes)?
        .checked_add(32)
}

/// Serialize one `RmtcRecord` into exactly `392` little-endian bytes.
pub fn encode_rmtc_record(rec: &RmtcRecord, out: &mut Vec<u8>) {
    for &id in &rec.top_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    for &lp in &rec.top_logprobs_f16 {
        out.extend_from_slice(&lp.to_le_bytes());
    }
    out.extend_from_slice(&rec.logsumexp.to_le_bytes());
    out.extend_from_slice(&rec.log_p_tail.to_le_bytes());
}

/// Decode and strictly validate one `392 B` `RmtcRecord`.
pub fn decode_rmtc_record(bytes: &[u8], vocab_size: u32, path: &Path) -> Result<RmtcRecord> {
    if bytes.len() != RMTC_REC_BYTES {
        return Err(corrupt_cache(path, format!("record len {} != {RMTC_REC_BYTES}", bytes.len())));
    }
    let mut top_ids = [0u32; RMTC_K_TOP];
    for (j, slot) in top_ids.iter_mut().enumerate() {
        let off = j * 4;
        *slot = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    }
    let mut top_logprobs_f16 = [0u16; RMTC_K_TOP];
    for (j, slot) in top_logprobs_f16.iter_mut().enumerate() {
        let off = 256 + j * 2;
        *slot = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    }
    let logsumexp = f32::from_le_bytes([bytes[384], bytes[385], bytes[386], bytes[387]]);
    let log_p_tail = f32::from_le_bytes([bytes[388], bytes[389], bytes[390], bytes[391]]);
    if !logsumexp.is_finite() {
        return Err(corrupt_cache(path, "non-finite logsumexp"));
    }
    if !(log_p_tail == f32::NEG_INFINITY || (log_p_tail.is_finite() && log_p_tail <= 0.0)) {
        return Err(corrupt_cache(path, format!("invalid log_p_tail {log_p_tail}")));
    }
    let expected_tail = compute_log_p_tail_t0(&top_ids, &top_logprobs_f16, vocab_size)
        .map_err(|e| corrupt_cache(path, e.to_string()))?;
    if expected_tail.to_bits() != log_p_tail.to_bits() {
        return Err(corrupt_cache(
            path,
            format!(
                "log_p_tail bit mismatch (stored 0x{:08x} != T0 0x{:08x})",
                log_p_tail.to_bits(),
                expected_tail.to_bits()
            ),
        ));
    }
    Ok(RmtcRecord {
        top_ids,
        top_logprobs_f16,
        logsumexp,
        log_p_tail,
    })
}

/// Atomically serialize and write a validated `RMTCACHE` v1 file (`dir/rel_name`).
/// Returns `(file_bytes, trailing_sha256_bytes)`.
pub fn write_rmtc_file(
    dir: &Path,
    rel_name: &str,
    header: &RmtcHeader,
    tokens: &[u32],
    sup_pos: &[u32],
    records: &[RmtcRecord],
) -> Result<(u64, [u8; 32])> {
    let target = dir.join(rel_name);
    validate_safe_rel_name(rel_name, &target)?;
    if tokens.len() as u64 != header.seq_len || sup_pos.len() as u64 != header.sup_len {
        return Err(Error::InvalidArgument("RMTCACHE header lengths mismatch slices".into()));
    }
    if records.len() != sup_pos.len() {
        return Err(Error::InvalidArgument("RMTCACHE records.len() != sup_pos.len()".into()));
    }
    if header.flags & RMTC_FLAG_EXACT == 0 {
        return Err(Error::InvalidArgument(
            "extent cache-teacher requires ExecMode::Exact (T2)".into(),
        ));
    }
    if header.seq_len < 2 || header.sup_len == 0 {
        return Err(Error::InvalidArgument(
            "RMTCACHE requires seq_len >= 2 and sup_len >= 1".into(),
        ));
    }
    for (i, &pos) in sup_pos.iter().enumerate() {
        if u64::from(pos).saturating_add(1) >= header.seq_len || (i > 0 && pos <= sup_pos[i - 1]) {
            return Err(Error::InvalidArgument(
                "RMTCACHE sup_pos must be strictly ascending and < seq_len - 1".into(),
            ));
        }
    }
    let total_len = expected_rmtc_file_len(header.seq_len, header.sup_len)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::InvalidArgument("RMTCACHE file length overflow".into()))?;
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(RMTC_MAGIC);
    buf.extend_from_slice(&RMTC_VERSION.to_le_bytes());
    buf.extend_from_slice(&(RMTC_K_TOP as u32).to_le_bytes());
    buf.extend_from_slice(&(RMTC_REC_BYTES as u32).to_le_bytes());
    buf.extend_from_slice(&header.vocab_size.to_le_bytes());
    buf.extend_from_slice(&header.flags.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&header.seq_len.to_le_bytes());
    buf.extend_from_slice(&header.sup_len.to_le_bytes());
    buf.extend_from_slice(&header.core_fp);
    buf.extend_from_slice(&header.doc_sha256);
    buf.extend_from_slice(&header.tok_sha256);
    buf.extend_from_slice(&[0u8; 16]);
    debug_assert_eq!(buf.len(), RMTC_HEADER_BYTES);

    for &tok in tokens {
        buf.extend_from_slice(&tok.to_le_bytes());
    }
    if !buf.len().is_multiple_of(8) {
        buf.extend_from_slice(&[0u8; 4]);
    }
    for &pos in sup_pos {
        buf.extend_from_slice(&pos.to_le_bytes());
    }
    if !buf.len().is_multiple_of(8) {
        buf.extend_from_slice(&[0u8; 4]);
    }
    for rec in records {
        encode_rmtc_record(rec, &mut buf);
    }
    let digest = crate::sha256::sha256(&buf);
    buf.extend_from_slice(&digest);
    debug_assert_eq!(buf.len(), total_len);
    atomic_write_file(dir, rel_name, &buf)?;
    Ok((buf.len() as u64, digest))
}

/// Fail-closed streaming reader and validator for an `RMTCACHE` v1 file.
pub fn read_rmtc_file(
    path: &Path,
    expected_core_fp: Option<&[u8; 32]>,
    expected_doc_sha: Option<&[u8; 32]>,
    expected_tok_sha: Option<&[u8; 32]>,
) -> Result<RmtcFile> {
    let mut f = open_nofollow_regular(path)?;
    let file_len = f
        .metadata()
        .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?
        .len();
    if file_len < (RMTC_HEADER_BYTES + 32) as u64 {
        return Err(corrupt_cache(path, format!("truncated file ({file_len} B)")));
    }
    let mut hdr = [0u8; RMTC_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| corrupt_cache(path, format!("header read failed: {e}")))?;
    if &hdr[0..8] != RMTC_MAGIC {
        return Err(corrupt_cache(path, "bad magic (expected RMTCACHE)"));
    }
    let u32_at = |o: usize| u32::from_le_bytes([hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3]]);
    let u64_at = |o: usize| {
        u64::from_le_bytes([
            hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3], hdr[o + 4], hdr[o + 5], hdr[o + 6],
            hdr[o + 7],
        ])
    };
    let ver = u32_at(8);
    let k_top = u32_at(12);
    let rec_bytes = u32_at(16);
    let vocab_size = u32_at(20);
    let flags = u32_at(24);
    let reserved = u32_at(28);
    let seq_len = u64_at(32);
    let sup_len = u64_at(40);
    if ver != RMTC_VERSION {
        return Err(corrupt_cache(path, format!("bad version {ver} (expected {RMTC_VERSION})")));
    }
    if k_top as usize != RMTC_K_TOP || rec_bytes as usize != RMTC_REC_BYTES {
        return Err(corrupt_cache(
            path,
            format!("bad k_top/rec_bytes ({k_top}/{rec_bytes})"),
        ));
    }
    if flags & RMTC_FLAG_EXACT == 0 || reserved != 0 || hdr[144..160] != [0u8; 16] {
        return Err(corrupt_cache(path, "invalid flags or non-zero reserved header bytes"));
    }
    if vocab_size < RMTC_K_TOP as u32 {
        return Err(corrupt_cache(path, format!("vocab_size {vocab_size} < {RMTC_K_TOP}")));
    }
    let want_len = expected_rmtc_file_len(seq_len, sup_len)
        .ok_or_else(|| corrupt_cache(path, "checked-math file length overflow"))?;
    if file_len != want_len {
        return Err(corrupt_cache(
            path,
            format!("file length mismatch ({file_len} B != expected {want_len} B)"),
        ));
    }
    let mut core_fp = [0u8; 32];
    let mut doc_sha256 = [0u8; 32];
    let mut tok_sha256 = [0u8; 32];
    core_fp.copy_from_slice(&hdr[48..80]);
    doc_sha256.copy_from_slice(&hdr[80..112]);
    tok_sha256.copy_from_slice(&hdr[112..144]);
    if let Some(exp) = expected_core_fp
        && &core_fp != exp
    {
        return Err(corrupt_cache(path, "core_fingerprint_sha256 mismatch"));
    }
    if let Some(exp) = expected_doc_sha
        && &doc_sha256 != exp
    {
        return Err(corrupt_cache(path, "doc_sha256 mismatch"));
    }
    if let Some(exp) = expected_tok_sha
        && &tok_sha256 != exp
    {
        return Err(corrupt_cache(path, "tok_sha256 mismatch"));
    }

    // Stream-verify trailing 32-byte SHA-256 before allocating payload vectors.
    f.seek(SeekFrom::Start(0))
        .map_err(|e| corrupt_cache(path, format!("seek failed: {e}")))?;
    let payload_len = file_len - 32;
    let mut hasher = Sha256::new();
    let mut limited = (&mut f).take(payload_len);
    let hashed = hasher
        .update_reader(&mut limited)
        .map_err(|e| corrupt_cache(path, format!("sha256 read failed: {e}")))?;
    if hashed != payload_len {
        return Err(corrupt_cache(path, "truncated payload during SHA-256"));
    }
    let mut stored_sha = [0u8; 32];
    f.read_exact(&mut stored_sha)
        .map_err(|e| corrupt_cache(path, format!("trailing sha256 read failed: {e}")))?;
    let got_sha = hasher.finalize();
    if got_sha != stored_sha {
        return Err(corrupt_cache(path, "trailing sha256 mismatch"));
    }

    let seq_n = usize::try_from(seq_len).map_err(|_| corrupt_cache(path, "seq_len overflow"))?;
    let sup_n = usize::try_from(sup_len).map_err(|_| corrupt_cache(path, "sup_len overflow"))?;
    f.seek(SeekFrom::Start(RMTC_HEADER_BYTES as u64))
        .map_err(|e| corrupt_cache(path, format!("seek payload failed: {e}")))?;

    let mut tok_bytes = vec![0u8; seq_n * 4];
    f.read_exact(&mut tok_bytes)
        .map_err(|e| corrupt_cache(path, format!("tokens read failed: {e}")))?;
    let tokens: Vec<u32> = tok_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if !(seq_n * 4).is_multiple_of(8) {
        let mut pad = [0u8; 4];
        f.read_exact(&mut pad)
            .map_err(|e| corrupt_cache(path, format!("tokens pad read failed: {e}")))?;
    }

    let mut sup_bytes = vec![0u8; sup_n * 4];
    f.read_exact(&mut sup_bytes)
        .map_err(|e| corrupt_cache(path, format!("sup_pos read failed: {e}")))?;
    let sup_pos: Vec<u32> = sup_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if seq_len < 2 || sup_len == 0 {
        return Err(corrupt_cache(
            path,
            format!("invalid lengths (seq_len={seq_len}, sup_len={sup_len})"),
        ));
    }
    for (i, &pos) in sup_pos.iter().enumerate() {
        if u64::from(pos).saturating_add(1) >= seq_len || (i > 0 && pos <= sup_pos[i - 1]) {
            return Err(corrupt_cache(
                path,
                format!("sup_pos[{i}] = {pos} not strictly ascending < seq_len - 1 ({seq_len})"),
            ));
        }
    }
    if !(sup_n * 4).is_multiple_of(8) {
        let mut pad = [0u8; 4];
        f.read_exact(&mut pad)
            .map_err(|e| corrupt_cache(path, format!("sup_pos pad read failed: {e}")))?;
    }

    let mut records = Vec::with_capacity(sup_n);
    let mut rec_buf = [0u8; RMTC_REC_BYTES];
    for _ in 0..sup_n {
        f.read_exact(&mut rec_buf)
            .map_err(|e| corrupt_cache(path, format!("record read failed: {e}")))?;
        records.push(decode_rmtc_record(&rec_buf, vocab_size, path)?);
    }

    Ok(RmtcFile {
        header: RmtcHeader {
            vocab_size,
            flags,
            seq_len,
            sup_len,
            core_fp,
            doc_sha256,
            tok_sha256,
        },
        tokens,
        sup_pos,
        records,
        file_sha256: stored_sha,
    })
}
