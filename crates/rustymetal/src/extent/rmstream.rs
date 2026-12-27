//! Write-once single-FD `RMSTREAM` v1 (`0..L_start` prefix stream), `128`-aligned half-buffer
//! double-buffered `PreadFile` + `F_NOCACHE` reader (`2 x 64 MiB` `Unpooled` `HostMem::zeroed`),
//! and cold-extent elision diagnostics (`approved-spec.md` §8.1 & §8.4).

use super::rmstream_aux::{
    RmStreamAuxChunkInput, RmStreamAuxSpec, append_chunk_aux, decode_chunk_aux,
};
use super::rmtc::{RMTC_REC_BYTES, RmtcRecord, decode_rmtc_record, encode_rmtc_record};
use super::staging::atomic_write_file;
use super::{open_nofollow_regular, validate_safe_rel_name};
use crate::alloc::Storage;
use crate::eval::{EvalTicket, eval_submit};
use crate::moe_store::METAL_BUFFER_OFFSET_ALIGN;
use crate::sha256::Sha256;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::HostMem;
use kernels::metal::sys::set_file_nocache;
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const RMSTREAM_MAGIC: &[u8; 8] = b"RMSTREAM";
pub const RMSTREAM_VERSION: u32 = 1;
pub const APFS_PAGE_SIZE: usize = 16 * 1024;
pub const CHUNK_HEADER_ALIGN: usize = METAL_BUFFER_OFFSET_ALIGN; // 256 B
pub const DEFAULT_HALF_BUF_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (128 MiB double buffer)
pub const RMSTREAM_MAX_CHUNK_TOK: usize = 4096;
const INDEX_ENTRY_BYTES: usize = 24;

/// `128`-aligned half-buffer clamp (`LOSS_CHUNK_ROWS = 128`, `approved-spec.md` §8.1):
/// `chunk_max_tok = min(4096, ((half_buf_bytes - 256) / (h_tok_bytes + 400)) & !127)`.
pub fn compute_chunk_max_tok(half_buf_bytes: usize, h_tok_bytes: usize) -> Result<usize> {
    let cap = half_buf_bytes.saturating_sub(CHUNK_HEADER_ALIGN);
    let stride = h_tok_bytes
        .checked_add(400)
        .ok_or_else(|| Error::InvalidArgument("prefix stream token stride overflow".into()))?;
    if stride == 0 || cap < stride.saturating_mul(128) {
        return Err(Error::Format(format!(
            "extent: REFUSED: prefix stream token stride {stride} B exceeds half-buffer budget {cap} B"
        )));
    }
    let raw = (cap / stride) & !127;
    if raw == 0 {
        return Err(Error::Format(format!(
            "extent: REFUSED: prefix stream token stride {stride} B exceeds half-buffer budget {cap} B"
        )));
    }
    Ok(raw.min(RMSTREAM_MAX_CHUNK_TOK))
}

/// Validated `RMSTREAM` v1 header (`256 B` padded to `16384 B`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmStreamHeader {
    pub l_start: u32,
    pub hc: u32,
    pub hidden_size: u32,
    pub h_dtype: Dtype,
    pub vocab_size: u32,
    pub chunk_count: u32,
    pub index_offset: u64,
    pub core_fp: [u8; 32],
    pub stream_key: [u8; 32],
    pub aux: RmStreamAuxSpec,
}

/// Trailing chunk directory entry (`24 B` LE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkIndexEntry {
    pub file_offset: u64,
    pub byte_len: u64,
    pub n_tok: u32,
    pub n_sup: u32,
}

/// One chunk written into `.rmts` during epoch-0 `no_grad` T2 `Exact` `0..L_start-1`.
#[derive(Clone, Debug)]
pub struct RmStreamChunkInput {
    /// Raw bytes of `h_{L_start}` `[n_tok, hc, D]` in `h_dtype` (little-endian, contiguous).
    pub h_bytes: Vec<u8>,
    pub tokens: Vec<u32>,
    pub sup_pos: Vec<u32>,
    pub records: Vec<RmtcRecord>,
}

/// Decoded chunk materialized into one `Unpooled` half-buffer.
pub struct LoadedRmStreamChunk {
    pub chunk_idx: usize,
    pub n_tok: usize,
    pub h: Array,
    pub tokens: Vec<u32>,
    pub sup_pos: Vec<u32>,
    pub records: Vec<RmtcRecord>,
    pub yoco_donors: Vec<(usize, Array, Array)>,
    pub ple_slice: Option<Array>,
}

fn corrupt_stream(path: &Path, reason: impl AsRef<str>) -> Error {
    Error::Format(format!(
        "extent: REFUSED: corrupt prefix stream '{}': {}",
        path.display(),
        reason.as_ref()
    ))
}

fn dtype_to_tag(dt: Dtype) -> Result<u32> {
    match dt {
        Dtype::F32 => Ok(0),
        Dtype::BF16 => Ok(1),
        Dtype::F16 => Ok(2),
        other => Err(Error::InvalidArgument(format!("unsupported RMSTREAM dtype {other:?}"))),
    }
}

fn tag_to_dtype(tag: u32, path: &Path) -> Result<Dtype> {
    match tag {
        0 => Ok(Dtype::F32),
        1 => Ok(Dtype::BF16),
        2 => Ok(Dtype::F16),
        other => Err(corrupt_stream(path, format!("unknown h_dtype tag {other}"))),
    }
}

/// Compute the deterministic `32 B` `stream_key` for `(core_fp, L_start, doc_sha256s, seq_len, dtype)`.
pub fn prefix_stream_key(
    core_fp: &[u8; 32],
    l_start: u32,
    doc_sha256s: &[String],
    seq_len: usize,
    h_dtype: Dtype,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"rustymetal.extent.rmstream.v1");
    h.update(core_fp);
    h.update_u64_le(u64::from(l_start));
    h.update_u64_le(seq_len as u64);
    h.update_u64_le(dtype_to_tag(h_dtype).unwrap_or(0) as u64);
    h.update_u64_le(doc_sha256s.len() as u64);
    for d in doc_sha256s {
        h.update_len_prefixed(d.as_bytes());
    }
    h.finalize()
}

/// Atomically write a flat write-once `RMSTREAM` v1 `.rmts` file (`APFS_PAGE_SIZE = 16384` aligned
/// header & chunks, `256 B` chunk header padding, trailing `ChunkIndexEntry[]` + `32 B` SHA-256).
#[allow(clippy::too_many_arguments)]
pub fn write_rmstream_file(
    dir: &Path,
    rel_name: &str,
    l_start: u32,
    hc: u32,
    hidden_size: u32,
    h_dtype: Dtype,
    vocab_size: u32,
    core_fp: [u8; 32],
    stream_key: [u8; 32],
    chunks: &[RmStreamChunkInput],
    half_buf_bytes: usize,
) -> Result<(u64, [u8; 32])> {
    write_rmstream_file_with_aux(
        dir, rel_name, l_start, hc, hidden_size, h_dtype, vocab_size, core_fp, stream_key,
        chunks, &RmStreamAuxSpec::default(), &[], half_buf_bytes,
    )
}

/// Atomically write an `RMSTREAM` v1 `.rmts` file with optional Gemma 4 YOCO donor `(K_d, V_d)`
/// and `ple_all[:, :, L_start..N, :]` auxiliary payloads (`approved-spec.md` §2 & §8.1).
#[allow(clippy::too_many_arguments)]
pub fn write_rmstream_file_with_aux(
    dir: &Path,
    rel_name: &str,
    l_start: u32,
    hc: u32,
    hidden_size: u32,
    h_dtype: Dtype,
    vocab_size: u32,
    core_fp: [u8; 32],
    stream_key: [u8; 32],
    chunks: &[RmStreamChunkInput],
    aux_spec: &RmStreamAuxSpec,
    aux_chunks: &[RmStreamAuxChunkInput],
    half_buf_bytes: usize,
) -> Result<(u64, [u8; 32])> {
    let target = dir.join(rel_name);
    validate_safe_rel_name(rel_name, &target)?;
    if chunks.is_empty() {
        return Err(Error::InvalidArgument("RMSTREAM requires at least 1 chunk".into()));
    }
    let dt_tag = dtype_to_tag(h_dtype)?;
    let elem_bytes = h_dtype.size();
    let h_tok_bytes = (hc as usize)
        .checked_mul(hidden_size as usize)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| Error::InvalidArgument("RMSTREAM h_tok_bytes overflow".into()))?;
    let total_tok_bytes = h_tok_bytes
        .checked_add(aux_spec.aux_tok_bytes(h_dtype)?)
        .ok_or_else(|| Error::InvalidArgument("RMSTREAM total_tok_bytes overflow".into()))?;
    let max_tok = compute_chunk_max_tok(half_buf_bytes, total_tok_bytes)?;

    let mut buf = vec![0u8; APFS_PAGE_SIZE];
    let mut index = Vec::with_capacity(chunks.len());

    for (ci, ch) in chunks.iter().enumerate() {
        let n_tok = ch.tokens.len();
        let n_sup = ch.sup_pos.len();
        if n_tok == 0 || n_tok > max_tok {
            return Err(Error::InvalidArgument(format!(
                "RMSTREAM chunk {ci} n_tok={n_tok} outside 1..={max_tok}"
            )));
        }
        if ch.records.len() != n_sup {
            return Err(Error::InvalidArgument("RMSTREAM records.len() != sup_pos.len()".into()));
        }
        let want_h_bytes = n_tok
            .checked_mul(h_tok_bytes)
            .ok_or_else(|| Error::InvalidArgument("RMSTREAM h_bytes overflow".into()))?;
        if ch.h_bytes.len() != want_h_bytes {
            return Err(Error::InvalidArgument(format!(
                "RMSTREAM chunk {ci} h_bytes {} != expected {want_h_bytes}",
                ch.h_bytes.len()
            )));
        }
        for (i, &pos) in ch.sup_pos.iter().enumerate() {
            if pos as usize >= n_tok || (i > 0 && pos <= ch.sup_pos[i - 1]) {
                return Err(Error::InvalidArgument(
                    "RMSTREAM sup_pos must be strictly ascending < n_tok".into(),
                ));
            }
        }
        let file_offset = buf.len() as u64;
        let h_offset_rel = CHUNK_HEADER_ALIGN as u64;
        let h_padded = want_h_bytes.next_multiple_of(8);
        let tok_offset_rel = h_offset_rel + h_padded as u64;
        let tok_padded = (n_tok * 4).next_multiple_of(8);
        let sup_offset_rel = tok_offset_rel + tok_padded as u64;
        let sup_padded = (n_sup * 4).next_multiple_of(8);
        let rec_offset_rel = sup_offset_rel + sup_padded as u64;
        let rec_bytes = n_sup * RMTC_REC_BYTES;
        let chunk_total_bytes = rec_offset_rel + rec_bytes as u64;
        if chunk_total_bytes as usize > half_buf_bytes {
            return Err(Error::Format(format!(
                "extent: REFUSED: prefix stream token stride {} B exceeds half-buffer budget {} B",
                h_tok_bytes + 400,
                half_buf_bytes.saturating_sub(CHUNK_HEADER_ALIGN)
            )));
        }

        let start_len = buf.len();
        buf.resize(start_len + CHUNK_HEADER_ALIGN, 0);
        let ch_hdr = &mut buf[start_len..start_len + 64];
        ch_hdr[0..4].copy_from_slice(&(ci as u32).to_le_bytes());
        ch_hdr[4..8].copy_from_slice(&(n_tok as u32).to_le_bytes());
        ch_hdr[8..12].copy_from_slice(&(n_sup as u32).to_le_bytes());
        ch_hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        ch_hdr[16..24].copy_from_slice(&h_offset_rel.to_le_bytes());
        ch_hdr[24..32].copy_from_slice(&(want_h_bytes as u64).to_le_bytes());
        ch_hdr[32..40].copy_from_slice(&tok_offset_rel.to_le_bytes());
        ch_hdr[40..48].copy_from_slice(&sup_offset_rel.to_le_bytes());
        ch_hdr[48..56].copy_from_slice(&rec_offset_rel.to_le_bytes());
        ch_hdr[56..64].copy_from_slice(&chunk_total_bytes.to_le_bytes());

        buf.extend_from_slice(&ch.h_bytes);
        buf.resize(start_len + tok_offset_rel as usize, 0);
        for &tok in &ch.tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        buf.resize(start_len + sup_offset_rel as usize, 0);
        for &pos in &ch.sup_pos {
            buf.extend_from_slice(&pos.to_le_bytes());
        }
        buf.resize(start_len + rec_offset_rel as usize, 0);
        for rec in &ch.records {
            encode_rmtc_record(rec, &mut buf);
        }
        debug_assert_eq!(buf.len() - start_len, chunk_total_bytes as usize);
        append_chunk_aux(&mut buf, start_len, aux_spec, aux_chunks.get(ci), n_tok, h_dtype)?;
        let final_chunk_bytes = (buf.len() - start_len) as u64;
        if final_chunk_bytes as usize > half_buf_bytes {
            return Err(Error::Format(format!(
                "extent: REFUSED: prefix stream token stride {} B exceeds half-buffer budget {} B",
                total_tok_bytes + 400,
                half_buf_bytes.saturating_sub(CHUNK_HEADER_ALIGN)
            )));
        }
        index.push(ChunkIndexEntry {
            file_offset,
            byte_len: final_chunk_bytes,
            n_tok: n_tok as u32,
            n_sup: n_sup as u32,
        });
        let aligned_end = buf.len().next_multiple_of(APFS_PAGE_SIZE);
        buf.resize(aligned_end, 0);
    }

    let index_offset = buf.len() as u64;
    for e in &index {
        buf.extend_from_slice(&e.file_offset.to_le_bytes());
        buf.extend_from_slice(&e.byte_len.to_le_bytes());
        buf.extend_from_slice(&e.n_tok.to_le_bytes());
        buf.extend_from_slice(&e.n_sup.to_le_bytes());
    }

    // Fill 256 B header at file start.
    buf[0..8].copy_from_slice(RMSTREAM_MAGIC);
    buf[8..12].copy_from_slice(&RMSTREAM_VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&(APFS_PAGE_SIZE as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&l_start.to_le_bytes());
    buf[20..24].copy_from_slice(&hc.to_le_bytes());
    buf[24..28].copy_from_slice(&hidden_size.to_le_bytes());
    buf[28..32].copy_from_slice(&dt_tag.to_le_bytes());
    buf[32..36].copy_from_slice(&vocab_size.to_le_bytes());
    buf[36..40].copy_from_slice(&(chunks.len() as u32).to_le_bytes());
    buf[40..48].copy_from_slice(&index_offset.to_le_bytes());
    buf[48..80].copy_from_slice(&core_fp);
    buf[80..112].copy_from_slice(&stream_key);
    aux_spec.encode_header(&mut buf[..256])?;

    let sha = crate::sha256::sha256(&buf);
    buf.extend_from_slice(&sha);
    atomic_write_file(dir, rel_name, &buf)?;
    Ok((buf.len() as u64, sha))
}

/// Double-buffered single-FD `PreadFile` + `F_NOCACHE` reader over `2 x half_buf_bytes` `Unpooled`
/// `HostMem::zeroed` storage (`128 MiB` default), verifying `Arc::get_mut` (`strong_count == 1`)
/// before reusing each half-buffer (`approved-spec.md` §8.1).
pub struct RmStreamReader {
    path: PathBuf,
    pub header: RmStreamHeader,
    pub index: Vec<ChunkIndexEntry>,
    file: File,
    half_bufs: [Arc<Storage>; 2],
    half_buf_bytes: usize,
    device: Device,
    pread_bytes: AtomicU64,
}

impl RmStreamReader {
    /// Open and SHA-256-verify an `RMSTREAM` v1 file using 1 `PreadFile` (`F_NOCACHE`) and allocate
    /// two `Unpooled` `HostMem::zeroed` half-buffers.
    pub fn open(
        path: &Path,
        expected_core_fp: Option<&[u8; 32]>,
        expected_stream_key: Option<&[u8; 32]>,
        half_buf_bytes: usize,
        device: Device,
    ) -> Result<Self> {
        let mut f = open_nofollow_regular(path)?;
        // Set `F_NOCACHE` BEFORE SHA-256 verification so opening a multi-GiB stream never
        // populates the OS page cache (`approved-spec.md` §8.1).
        set_file_nocache(&f, true)?;
        let file_len = f
            .metadata()
            .map_err(|e| Error::Io(format!("extent: {}: {e}", path.display())))?
            .len();
        if file_len < (APFS_PAGE_SIZE + 32) as u64 {
            return Err(corrupt_stream(path, format!("truncated file ({file_len} B)")));
        }
        let mut hdr = [0u8; 256];
        f.read_exact(&mut hdr)
            .map_err(|e| corrupt_stream(path, format!("header read failed: {e}")))?;
        if &hdr[0..8] != RMSTREAM_MAGIC {
            return Err(corrupt_stream(path, "bad magic (expected RMSTREAM)"));
        }
        let u32_at = |o: usize| u32::from_le_bytes([hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3], hdr[o + 4], hdr[o + 5], hdr[o + 6],
                hdr[o + 7],
            ])
        };
        let ver = u32_at(8);
        let chunk_align = u32_at(12) as usize;
        if ver != RMSTREAM_VERSION || chunk_align != APFS_PAGE_SIZE {
            return Err(corrupt_stream(
                path,
                format!("bad version/align ({ver}/{chunk_align})"),
            ));
        }
        let l_start = u32_at(16);
        let hc = u32_at(20);
        let hidden_size = u32_at(24);
        let h_dtype = tag_to_dtype(u32_at(28), path)?;
        let vocab_size = u32_at(32);
        let chunk_count = u32_at(36);
        let index_offset = u64_at(40);
        let mut core_fp = [0u8; 32];
        let mut stream_key = [0u8; 32];
        core_fp.copy_from_slice(&hdr[48..80]);
        stream_key.copy_from_slice(&hdr[80..112]);
        let aux = RmStreamAuxSpec::decode_header(&hdr, path)?;
        if let Some(exp) = expected_core_fp
            && &core_fp != exp
        {
            return Err(corrupt_stream(path, "core_fingerprint_sha256 mismatch"));
        }
        if let Some(exp) = expected_stream_key
            && &stream_key != exp
        {
            return Err(corrupt_stream(path, "stream_key mismatch"));
        }
        let idx_bytes = u64::from(chunk_count)
            .checked_mul(INDEX_ENTRY_BYTES as u64)
            .ok_or_else(|| corrupt_stream(path, "index length overflow"))?;
        if index_offset < APFS_PAGE_SIZE as u64
            || index_offset.checked_add(idx_bytes).and_then(|e| e.checked_add(32)) != Some(file_len)
        {
            return Err(corrupt_stream(path, "index_offset / file_len mismatch"));
        }
        // Verify trailing 32-byte SHA-256.
        f.seek(SeekFrom::Start(0))
            .map_err(|e| corrupt_stream(path, format!("seek failed: {e}")))?;
        let payload_len = file_len - 32;
        let mut hasher = Sha256::new();
        let mut limited = (&mut f).take(payload_len);
        let hashed = hasher
            .update_reader(&mut limited)
            .map_err(|e| corrupt_stream(path, format!("sha256 read failed: {e}")))?;
        if hashed != payload_len {
            return Err(corrupt_stream(path, "truncated payload"));
        }
        let mut stored_sha = [0u8; 32];
        f.read_exact(&mut stored_sha)
            .map_err(|e| corrupt_stream(path, format!("sha256 trailer read failed: {e}")))?;
        if hasher.finalize() != stored_sha {
            return Err(corrupt_stream(path, "trailing sha256 mismatch"));
        }

        // Read chunk index.
        f.seek(SeekFrom::Start(index_offset))
            .map_err(|e| corrupt_stream(path, format!("seek index failed: {e}")))?;
        let mut idx_raw = vec![0u8; idx_bytes as usize];
        f.read_exact(&mut idx_raw)
            .map_err(|e| corrupt_stream(path, format!("read index failed: {e}")))?;
        let mut index = Vec::with_capacity(chunk_count as usize);
        for chunk in idx_raw.as_chunks::<INDEX_ENTRY_BYTES>().0 {
            let file_offset = u64::from_le_bytes(chunk[0..8].try_into().unwrap_or([0; 8]));
            let byte_len = u64::from_le_bytes(chunk[8..16].try_into().unwrap_or([0; 8]));
            let n_tok = u32::from_le_bytes(chunk[16..20].try_into().unwrap_or([0; 4]));
            let n_sup = u32::from_le_bytes(chunk[20..24].try_into().unwrap_or([0; 4]));
            if byte_len as usize > half_buf_bytes
                || file_offset < APFS_PAGE_SIZE as u64
                || file_offset.checked_add(byte_len).is_none_or(|e| e > index_offset)
            {
                return Err(corrupt_stream(path, "chunk index entry out of bounds"));
            }
            index.push(ChunkIndexEntry { file_offset, byte_len, n_tok, n_sup });
        }

        let b0 = Arc::new(Storage::from_host_mem(HostMem::zeroed(half_buf_bytes)?)?);
        let b1 = Arc::new(Storage::from_host_mem(HostMem::zeroed(half_buf_bytes)?)?);
        Ok(Self {
            path: path.to_path_buf(),
            header: RmStreamHeader {
                l_start,
                hc,
                hidden_size,
                h_dtype,
                vocab_size,
                chunk_count,
                index_offset,
                core_fp,
                stream_key,
                aux,
            },
            index,
            file: f,
            half_bufs: [b0, b1],
            half_buf_bytes,
            device,
            pread_bytes: AtomicU64::new(0),
        })
    }

    pub fn total_pread_bytes(&self) -> u64 {
        self.pread_bytes.load(Ordering::Relaxed)
    }

    /// Read chunk `chunk_idx` into half-buffer `slot = chunk_idx & 1`, enforcing `Arc::get_mut`
    /// (`strong_count == 1`) before writing and returning a validated [`LoadedRmStreamChunk`].
    pub fn load_chunk(&mut self, chunk_idx: usize) -> Result<LoadedRmStreamChunk> {
        let entry = self
            .index
            .get(chunk_idx)
            .copied()
            .ok_or_else(|| Error::InvalidArgument(format!("chunk_idx {chunk_idx} out of range")))?;
        let slot = chunk_idx & 1;
        let byte_len = entry.byte_len as usize;
        if byte_len > self.half_buf_bytes || byte_len < CHUNK_HEADER_ALIGN {
            return Err(corrupt_stream(&self.path, "chunk exceeds half-buffer"));
        }
        let st_mut = Arc::get_mut(&mut self.half_bufs[slot]).ok_or_else(|| {
            Error::Internal(format!(
                "RMSTREAM half-buffer {slot} still borrowed (strong_count != 1); await EvalTicket first"
            ))
        })?;
        st_mut
            .read_exact_from_file_at(0, &self.file, entry.file_offset, byte_len)
            .map_err(|e| Error::Io(format!("RMSTREAM pread {}: {e}", self.path.display())))?;
        self.pread_bytes.fetch_add(entry.byte_len, Ordering::Relaxed);

        let hdr_raw = st_mut.buffer().to_vec::<u8>(0, 128)?;
        let u32_at = |o: usize| u32::from_le_bytes([hdr_raw[o], hdr_raw[o + 1], hdr_raw[o + 2], hdr_raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                hdr_raw[o], hdr_raw[o + 1], hdr_raw[o + 2], hdr_raw[o + 3], hdr_raw[o + 4],
                hdr_raw[o + 5], hdr_raw[o + 6], hdr_raw[o + 7],
            ])
        };
        let got_idx = u32_at(0) as usize;
        let n_tok = u32_at(4) as usize;
        let n_sup = u32_at(8) as usize;
        let h_off = u64_at(16) as usize;
        let h_len = u64_at(24) as usize;
        let tok_off = u64_at(32) as usize;
        let sup_off = u64_at(40) as usize;
        let rec_off = u64_at(48) as usize;
        let tot = u64_at(56) as usize;
        if got_idx != chunk_idx || n_tok != entry.n_tok as usize || n_sup != entry.n_sup as usize || tot != byte_len {
            return Err(corrupt_stream(&self.path, format!("chunk {chunk_idx} header mismatch")));
        }
        let want_h_len = n_tok
            .checked_mul(self.header.hc as usize)
            .and_then(|v| v.checked_mul(self.header.hidden_size as usize))
            .and_then(|v| v.checked_mul(self.header.h_dtype.size()))
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} h_bytes overflow")))?;
        let h_end = h_off
            .checked_add(h_len)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} h_end overflow")))?;
        let tok_bytes = n_tok
            .checked_mul(4)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} tok_bytes overflow")))?;
        let sup_bytes = n_sup
            .checked_mul(4)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} sup_bytes overflow")))?;
        let rec_bytes = n_sup
            .checked_mul(RMTC_REC_BYTES)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} rec_bytes overflow")))?;
        let tok_end = tok_off
            .checked_add(tok_bytes)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} tok_end overflow")))?;
        let sup_end = sup_off
            .checked_add(sup_bytes)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} sup_end overflow")))?;
        let rec_end = rec_off
            .checked_add(rec_bytes)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} rec_end overflow")))?;
        if h_off != CHUNK_HEADER_ALIGN
            || h_len != want_h_len
            || h_end > tok_off
            || tok_end > sup_off
            || sup_end > rec_off
            || rec_end > byte_len
        {
            return Err(corrupt_stream(&self.path, format!("chunk {chunk_idx} payload layout out of bounds")));
        }
        let meta_len = byte_len
            .checked_sub(tok_off)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} tok_off > byte_len")))?;
        let meta_raw = st_mut.buffer().to_vec::<u8>(tok_off, meta_len)?;
        let tokens: Vec<u32> = meta_raw[..tok_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let sup_rel = sup_off
            .checked_sub(tok_off)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} sup_off < tok_off")))?;
        let sup_pos: Vec<u32> = meta_raw[sup_rel..sup_rel + sup_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for (i, &pos) in sup_pos.iter().enumerate() {
            if pos as usize >= n_tok || (i > 0 && pos <= sup_pos[i - 1]) {
                return Err(corrupt_stream(
                    &self.path,
                    format!("chunk {chunk_idx} sup_pos[{i}] = {pos} not strictly ascending < {n_tok}"),
                ));
            }
        }
        let rec_rel = rec_off
            .checked_sub(tok_off)
            .ok_or_else(|| corrupt_stream(&self.path, format!("chunk {chunk_idx} rec_off < tok_off")))?;
        let mut records = Vec::with_capacity(n_sup);
        for i in 0..n_sup {
            let r0 = rec_rel + i * RMTC_REC_BYTES;
            records.push(decode_rmtc_record(&meta_raw[r0..r0 + RMTC_REC_BYTES], self.header.vocab_size, &self.path)?);
        }
        // Zero-copy view of `h_{L_start}` in the `Unpooled` half-buffer (`[1, n_tok, D]` or `[n_tok, hc, D]`).
        let shape: Vec<usize> = if self.header.hc == 1 {
            vec![1, n_tok, self.header.hidden_size as usize]
        } else {
            vec![n_tok, self.header.hc as usize, self.header.hidden_size as usize]
        };
        let h = Array::from_storage(
            Arc::clone(&self.half_bufs[slot]),
            self.header.h_dtype,
            &shape,
            h_off / self.header.h_dtype.size(),
            self.device,
        )?;
        let (yoco_donors, ple_slice) = decode_chunk_aux(
            &hdr_raw,
            &self.header.aux,
            &self.half_bufs[slot],
            n_tok,
            self.header.h_dtype,
            byte_len,
            rec_end,
            self.device,
            &self.path,
        )?;
        Ok(LoadedRmStreamChunk { chunk_idx, n_tok, h, tokens, sup_pos, records, yoco_donors, ple_slice })
    }

    /// Execute an epoch over all chunks overlapping GPU `eval_submit` of chunk `c` with `pread` of
    /// chunk `c + 1` in the opposite half-buffer, awaiting `EvalTicket::wait()` before reusing a slot.
    pub fn stream_epoch<F>(&mut self, mut on_chunk: F) -> Result<()>
    where
        F: FnMut(LoadedRmStreamChunk) -> Result<Option<Vec<Array>>>,
    {
        let n = self.index.len();
        if n == 0 {
            return Ok(());
        }
        let mut prev_ticket: Option<EvalTicket> = None;
        let mut cur = self.load_chunk(0)?;
        for c in 0..n {
            let cur_ticket = {
                let roots = on_chunk(cur)?;
                if let Some(ref arrs) = roots {
                    let refs: Vec<&Array> = arrs.iter().collect();
                    Some(eval_submit(&refs)?)
                } else {
                    None
                }
            };
            if let Some(t) = prev_ticket.take() {
                t.wait()?;
            }
            if c + 1 < n {
                cur = self.load_chunk(c + 1)?;
            } else {
                if let Some(t) = cur_ticket {
                    t.wait()?;
                }
                break;
            }
            prev_ticket = cur_ticket;
        }
        Ok(())
    }

    /// Pipelined stateful epoch driver: builds chunk `c`'s graph via `on_build`, submits it via
    /// `eval_submit`, overlaps `pread` of chunk `c + 1` into the opposite half-buffer, then awaits
    /// chunk `c`'s `EvalTicket` and calls `on_done` before building chunk `c + 1`.
    pub fn stream_epoch_pipelined<C, S, FBuild, FDone>(
        &mut self,
        ctx: &mut C,
        mut on_build: FBuild,
        mut on_done: FDone,
    ) -> Result<()>
    where
        FBuild: FnMut(&mut C, LoadedRmStreamChunk) -> Result<(Vec<Array>, S)>,
        FDone: FnMut(&mut C, S) -> Result<()>,
    {
        let n = self.index.len();
        if n == 0 {
            return Ok(());
        }
        let mut cur = self.load_chunk(0)?;
        for c in 0..n {
            let (ticket, state) = {
                let (roots, st) = on_build(ctx, cur)?;
                let refs: Vec<&Array> = roots.iter().collect();
                let tk = if refs.is_empty() { None } else { Some(eval_submit(&refs)?) };
                (tk, st)
            };
            let next_chunk = if c + 1 < n {
                Some(self.load_chunk(c + 1)?)
            } else {
                None
            };
            if let Some(tk) = ticket {
                tk.wait()?;
            }
            on_done(ctx, state)?;
            if let Some(nc) = next_chunk {
                cur = nc;
            } else {
                break;
            }
        }
        Ok(())
    }
}

/// Cold-extent elision checker (`approved-spec.md` §8.1 & §8.4): given routed expert IDs
/// `idx_u32` for `layer` and sealed extent intervals `(extent_id, start_e, count_e)`, returns any
/// hit `(extent_id, hit_count)` along with the pinned warning string. When empty, sealed FDs
/// receive `0` `pread` bytes.
pub fn check_cold_sealed_hits(
    layer: usize,
    routed_ids: &[u32],
    sealed_ranges: &[(&str, usize, usize)],
) -> Vec<(String, usize, String)> {
    let mut out = Vec::new();
    for &(id, start_e, count_e) in sealed_ranges {
        let end_e = start_e.saturating_add(count_e);
        let hits = routed_ids
            .iter()
            .filter(|&&e| (e as usize) >= start_e && (e as usize) < end_e)
            .count();
        if hits > 0 {
            let warn = format!(
                "extent: warning: cold sealed extent '{id}' received {hits} routed tokens at layer {layer}; demand-loading segment"
            );
            out.push((id.to_owned(), hits, warn));
        }
    }
    out
}
