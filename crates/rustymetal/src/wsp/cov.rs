//! Binary `.cov` covariance cache (`RMXWCOV\0` v1) with TOC-only reader, streaming single-entry
//! loader, SHA-256 header & entry integrity verification, and crash-safe atomic staging.

use super::atomic_io::{check_write_destination, sync_parent_dir_with};
use super::low_rank::{decode_f64_hex, encode_f64_hex};
use crate::json::{self, Json};
use crate::sha256::{Sha256, format_hex};
use crate::{Error, Result};
use reference::cholesky::{NB, PackedTileCholesky};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const O_NOFOLLOW: i32 = 0x0100;
static COV_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub const COV_MAGIC: &[u8; 8] = b"RMXWCOV\0";
pub const COV_VERSION: u32 = 1;
pub const COV_JSON_FORMAT: &str = "rustymetal.wsp.cov/1";
pub const COV_MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
pub const COV_MAX_DIM: usize = 65_536;
pub const COV_TILE_NB: usize = NB;
pub const COV_TILE_BYTES: u64 = (NB * NB * 8) as u64;
pub const COV_MICROBATCH_TOKENS: usize = 512;
pub const ALGO_DENSE_MM32: &str = "wsp-cov-dense-mm32-v1";
pub const ALGO_MOE_F64: &str = "wsp-cov-moe-f64-v1";

/// Deterministic SHA-256 of corpus token IDs + `--ctx` + `--max-tokens`.
pub fn cov_corpus_sha256(tokens: &[u32], ctx: usize, max_tokens: Option<usize>) -> String {
    let mut h = Sha256::new();
    h.update(b"rustymetal-wsp-cov-corpus-v1\0");
    h.update_u64_le(ctx as u64);
    h.update(&[u8::from(max_tokens.is_some())]);
    h.update_u64_le(max_tokens.unwrap_or(0) as u64);
    h.update_u64_le(tokens.len() as u64);
    for &t in tokens {
        h.update_u32_le(t);
    }
    h.finalize_hex()
}

/// Checked lower-triangular tile count `nt * (nt + 1) / 2` for dimension `dim` (`<= 65536`).
pub fn checked_num_tiles(dim: usize) -> Result<usize> {
    if dim == 0 || dim > COV_MAX_DIM {
        return Err(Error::InvalidArgument(format!(
            "WSP cov dimension {dim} out of range 1..={COV_MAX_DIM}"
        )));
    }
    let nt = dim.div_ceil(COV_TILE_NB);
    nt.checked_mul(nt + 1)
        .map(|v| v / 2)
        .ok_or_else(|| Error::InvalidArgument("WSP cov tile count overflow".into()))
}

/// Ascending diagonal trace of a packed lower-triangular Gram matrix in T0 `f64`.
pub fn packed_gram_trace_t0(gram: &PackedTileCholesky) -> f64 {
    let n = gram.dim();
    let nt = gram.num_tile_blocks();
    let mut tr = 0.0_f64;
    for b in 0..nt {
        let kb = (n - b * NB).min(NB);
        let tile = gram.tile(b, b);
        for r in 0..kb {
            tr += tile[r * NB + r];
        }
    }
    tr
}

/// Metadata for one target Gram matrix inside a `.cov` file TOC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CovEntryMeta {
    pub layer: usize,
    pub target_kind: String,
    pub expert: Option<usize>,
    pub algo_tag: String,
    pub dim: usize,
    pub num_tiles: usize,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub trace_f64_bits_hex: String,
    pub entry_sha256: String,
}

/// Parsed JSON header TOC of a `.cov` (`RMXWCOV\0` v1) file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CovHeader {
    pub format: String,
    pub w0_sha256: String,
    pub corpus_sha256: String,
    pub microbatch_tokens: usize,
    pub tile_nb: usize,
    pub token_count: u64,
    pub entries: Vec<CovEntryMeta>,
}

struct TmpUnlink(Option<PathBuf>);
impl Drop for TmpUnlink {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn open_sibling_tmp(parent: &Path, tag: &str) -> Result<(PathBuf, File, TmpUnlink)> {
    if !parent.exists() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    }
    let mut rand_b = [0u8; 8];
    if File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut rand_b))
        .is_err()
    {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        rand_b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    let rand: String = rand_b.iter().map(|b| format!("{b:02x}")).collect();
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = COV_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = parent.join(format!(".rxwsp-{tag}-{rand}-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(&p)
        {
            Ok(f) => return Ok((p.clone(), f, TmpUnlink(Some(p)))),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", p.display()))),
        }
    }
    Err(Error::Io(format!("{}: no free temp file name", parent.display())))
}

/// Streaming `.cov` writer that flushes each finished `PackedTileCholesky` to a staged temp file
/// so RAM holds only one layer chunk at a time, then atomically writes and renames `RMXWCOV\0` v1.
pub struct CovStreamingWriter {
    parent: PathBuf,
    body_path: PathBuf,
    body_file: File,
    _body_guard: TmpUnlink,
    body_offset: u64,
    entries: Vec<CovEntryMeta>,
}

impl CovStreamingWriter {
    pub fn new(dst: &Path, active_inputs: &[&Path]) -> Result<Self> {
        check_write_destination(dst, active_inputs)?;
        let parent = dst
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let (body_path, body_file, guard) = open_sibling_tmp(&parent, "covbody")?;
        Ok(Self {
            parent,
            body_path,
            body_file,
            _body_guard: guard,
            body_offset: 0,
            entries: Vec::new(),
        })
    }

    /// Stream one completed Gram matrix's raw LE `f64` tiles to the staged body file.
    pub fn push_entry(
        &mut self,
        layer: usize,
        target_kind: &str,
        expert: Option<usize>,
        algo_tag: &str,
        gram: &PackedTileCholesky,
    ) -> Result<()> {
        let dim = gram.dim();
        let num_tiles = checked_num_tiles(dim)?;
        let tiles = gram.raw_tiles();
        if tiles.len() != num_tiles {
            return Err(Error::Internal(format!(
                "cov push_entry: tile count {} != expected {num_tiles}",
                tiles.len()
            )));
        }
        let byte_len = (num_tiles as u64)
            .checked_mul(COV_TILE_BYTES)
            .ok_or_else(|| Error::InvalidArgument("cov entry byte_len overflow".into()))?;
        let tr = packed_gram_trace_t0(gram);
        if !tr.is_finite() || tr < 0.0 {
            return Err(Error::Format(format!(
                "wsp build-cov: non-finite value ({tr}) in gram_trace at layer {layer} target {target_kind}; aborting without writing cache"
            )));
        }
        let mut h = Sha256::new();
        let mut tile_buf = vec![0u8; COV_TILE_BYTES as usize];
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", self.body_path.display()));
        for tile in tiles {
            for (i, &val) in tile.iter().enumerate() {
                tile_buf[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
            h.update(&tile_buf);
            self.body_file.write_all(&tile_buf).map_err(io)?;
        }
        let entry_sha256 = h.finalize_hex();
        self.entries.push(CovEntryMeta {
            layer,
            target_kind: target_kind.to_string(),
            expert,
            algo_tag: algo_tag.to_string(),
            dim,
            num_tiles,
            byte_offset: self.body_offset,
            byte_len,
            trace_f64_bits_hex: format!("{:016x}", tr.to_bits()),
            entry_sha256,
        });
        self.body_offset = self
            .body_offset
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidArgument("cov total byte_len overflow".into()))?;
        Ok(())
    }

    fn build_header_json(
        &self,
        w0_sha256: &str,
        corpus_sha256: &str,
        token_count: u64,
        base_offset: u64,
    ) -> String {
        let entries_json: Vec<Json> = self
            .entries
            .iter()
            .map(|e| {
                Json::Object(vec![
                    ("layer".into(), Json::from_u64(e.layer as u64)),
                    ("target_kind".into(), Json::String(e.target_kind.clone())),
                    (
                        "expert".into(),
                        e.expert.map_or(Json::Null, |x| Json::from_u64(x as u64)),
                    ),
                    ("algo_tag".into(), Json::String(e.algo_tag.clone())),
                    ("dim".into(), Json::from_u64(e.dim as u64)),
                    ("num_tiles".into(), Json::from_u64(e.num_tiles as u64)),
                    ("byte_offset".into(), Json::from_u64(base_offset + e.byte_offset)),
                    ("byte_len".into(), Json::from_u64(e.byte_len)),
                    ("trace_f64_bits_hex".into(), Json::String(e.trace_f64_bits_hex.clone())),
                    ("entry_sha256".into(), Json::String(e.entry_sha256.clone())),
                ])
            })
            .collect();
        let root = Json::Object(vec![
            ("format".into(), Json::String(COV_JSON_FORMAT.into())),
            ("w0_sha256".into(), Json::String(w0_sha256.into())),
            ("corpus_sha256".into(), Json::String(corpus_sha256.into())),
            ("microbatch_tokens".into(), Json::from_u64(COV_MICROBATCH_TOKENS as u64)),
            ("tile_nb".into(), Json::from_u64(COV_TILE_NB as u64)),
            ("token_count".into(), Json::from_u64(token_count)),
            ("entries".into(), Json::Array(entries_json)),
        ]);
        root.to_json()
    }

    /// Finalize the header (`hdr_sha256`), stream-copy the body, `sync_all`, verify `(dev, ino)`,
    /// and atomically rename to `dst`.
    pub fn finish(
        mut self,
        dst: &Path,
        w0_sha256: &str,
        corpus_sha256: &str,
        token_count: u64,
        active_inputs: &[&Path],
    ) -> Result<CovHeader> {
        self.body_file
            .flush()
            .map_err(|e| Error::Io(format!("{}: {e}", self.body_path.display())))?;
        // Fixed-point header sizing so `byte_offset` fields inside `hdr_json` match exact payload start.
        const PREFIX_LEN: u64 = 8 + 4 + 8 + 32;
        let mut base = PREFIX_LEN;
        let mut hdr_json = String::new();
        for _ in 0..8 {
            hdr_json = self.build_header_json(w0_sha256, corpus_sha256, token_count, base);
            let next_base = PREFIX_LEN + hdr_json.len() as u64;
            if next_base == base {
                break;
            }
            base = next_base;
        }
        if (hdr_json.len() as u64) > COV_MAX_HEADER_BYTES {
            return Err(Error::InvalidArgument(format!(
                "WSP cov header exceeds maximum {} bytes",
                COV_MAX_HEADER_BYTES
            )));
        }
        let mut h = Sha256::new();
        h.update(hdr_json.as_bytes());
        let hdr_sha = h.finalize();

        let (tmp_path, mut out_file, mut out_guard) = open_sibling_tmp(&self.parent, "cov")?;
        let io_out = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
        let open_md = out_file.metadata().map_err(io_out)?;
        let expected_id = (open_md.dev(), open_md.ino());

        out_file.write_all(COV_MAGIC).map_err(io_out)?;
        out_file.write_all(&COV_VERSION.to_le_bytes()).map_err(io_out)?;
        out_file
            .write_all(&(hdr_json.len() as u64).to_le_bytes())
            .map_err(io_out)?;
        out_file.write_all(&hdr_sha).map_err(io_out)?;
        out_file.write_all(hdr_json.as_bytes()).map_err(io_out)?;

        // Stream-copy staged body in 8 MiB chunks.
        let mut copy_buf = vec![0u8; 8 << 20];
        let mut pos = 0u64;
        while pos < self.body_offset {
            let take = ((self.body_offset - pos) as usize).min(copy_buf.len());
            self.body_file
                .read_exact_at(&mut copy_buf[..take], pos)
                .map_err(|e| Error::Io(format!("{}: {e}", self.body_path.display())))?;
            out_file.write_all(&copy_buf[..take]).map_err(io_out)?;
            pos += take as u64;
        }
        out_file.flush().map_err(io_out)?;
        out_file.sync_all().map_err(io_out)?;
        drop(out_file);

        check_write_destination(dst, active_inputs)?;
        let cur_md = std::fs::symlink_metadata(&tmp_path).map_err(io_out)?;
        let still_ours = !cur_md.file_type().is_symlink()
            && cur_md.file_type().is_file()
            && (cur_md.dev(), cur_md.ino()) == expected_id;
        if !still_ours {
            out_guard.0 = None;
            return Err(Error::Io(format!(
                "{}: staged temporary file changed before rename",
                tmp_path.display()
            )));
        }
        std::fs::rename(&tmp_path, dst).map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
        out_guard.0 = None;
        let _ = sync_parent_dir_with(&self.parent, |d| File::open(d).and_then(|f| f.sync_all()))?;

        let entries = self
            .entries
            .into_iter()
            .map(|mut e| {
                e.byte_offset += base;
                e
            })
            .collect();
        Ok(CovHeader {
            format: COV_JSON_FORMAT.to_string(),
            w0_sha256: w0_sha256.to_string(),
            corpus_sha256: corpus_sha256.to_string(),
            microbatch_tokens: COV_MICROBATCH_TOKENS,
            tile_nb: COV_TILE_NB,
            token_count,
            entries,
        })
    }
}

fn cov_integrity_err(path: &Path, layer: usize, target: &str, reason: &str) -> Error {
    Error::Format(format!(
        "WSP cov cache {} entry (layer={layer}, target={target}): integrity check failed ({reason})",
        path.display()
    ))
}

fn cov_key_mismatch_err(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "WSP cov cache {}: key mismatch (w0_sha256, corpus_sha256, or layer/target)",
        path.display()
    ))
}

/// TOC-only `.cov` reader streaming one validated target entry at a time (`O(1)` Gram residency).
pub struct CovCacheReader {
    path: PathBuf,
    file: File,
    header: CovHeader,
}

impl CovCacheReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = File::open(&path).map_err(io)?;
        let md = file.metadata().map_err(io)?;
        if !md.is_file() {
            return Err(cov_integrity_err(&path, 0, "header", "not a regular file"));
        }
        let file_len = md.len();
        if file_len < 52 {
            return Err(cov_integrity_err(&path, 0, "header", "truncated prefix"));
        }
        let mut prefix = [0u8; 52];
        file.read_exact(&mut prefix).map_err(io)?;
        if &prefix[0..8] != COV_MAGIC {
            return Err(cov_integrity_err(&path, 0, "header", "bad magic"));
        }
        let ver = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
        if ver != COV_VERSION {
            return Err(cov_integrity_err(&path, 0, "header", "unsupported version"));
        }
        let hdr_len = u64::from_le_bytes([
            prefix[12], prefix[13], prefix[14], prefix[15], prefix[16], prefix[17], prefix[18],
            prefix[19],
        ]);
        if hdr_len == 0 || hdr_len > COV_MAX_HEADER_BYTES || 52u64.saturating_add(hdr_len) > file_len
        {
            return Err(cov_integrity_err(&path, 0, "header", "invalid hdr_len"));
        }
        let want_hdr_sha = &prefix[20..52];
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr_bytes).map_err(io)?;
        let mut h = Sha256::new();
        h.update(&hdr_bytes);
        if h.finalize().as_slice() != want_hdr_sha {
            return Err(cov_integrity_err(&path, 0, "header", "hdr_sha256 mismatch"));
        }
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|_| cov_integrity_err(&path, 0, "header", "invalid UTF-8"))?;
        let root = json::parse(hdr_str)
            .map_err(|_| cov_integrity_err(&path, 0, "header", "malformed header JSON"))?;
        let header = parse_cov_header(&root, &path, 52 + hdr_len, file_len)?;
        Ok(Self { path, file, header })
    }

    pub fn header(&self) -> &CovHeader {
        &self.header
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn verify_w0_sha256(&self, expected_w0_sha256: &str) -> Result<()> {
        if self.header.w0_sha256 != expected_w0_sha256 {
            return Err(cov_key_mismatch_err(&self.path));
        }
        Ok(())
    }

    pub fn verify_corpus_sha256(&self, expected_corpus_sha256: &str) -> Result<()> {
        if self.header.corpus_sha256 != expected_corpus_sha256 {
            return Err(cov_key_mismatch_err(&self.path));
        }
        Ok(())
    }

    /// Stream and validate ONE target Gram entry into a freshly allocated `PackedTileCholesky`.
    pub fn load_entry(
        &self,
        layer: usize,
        target_kind: &str,
        expert: Option<usize>,
        expected_dim: usize,
    ) -> Result<PackedTileCholesky> {
        let entry = self
            .header
            .entries
            .iter()
            .find(|e| e.layer == layer && e.target_kind == target_kind && e.expert == expert)
            .ok_or_else(|| cov_key_mismatch_err(&self.path))?;
        if entry.dim != expected_dim || expected_dim == 0 || expected_dim > COV_MAX_DIM {
            return Err(cov_integrity_err(
                &self.path,
                layer,
                target_kind,
                "dimension mismatch",
            ));
        }
        let expected_tiles = checked_num_tiles(expected_dim)?;
        if entry.num_tiles != expected_tiles
            || entry.byte_len != (expected_tiles as u64) * COV_TILE_BYTES
        {
            return Err(cov_integrity_err(
                &self.path,
                layer,
                target_kind,
                "byte_len/num_tiles mismatch",
            ));
        }

        let mut raw = vec![0u8; entry.byte_len as usize];
        self.file
            .read_exact_at(&mut raw, entry.byte_offset)
            .map_err(|_| cov_integrity_err(&self.path, layer, target_kind, "truncated payload"))?;

        let mut h = Sha256::new();
        h.update(&raw);
        if format_hex(&h.finalize()) != entry.entry_sha256 {
            return Err(cov_integrity_err(
                &self.path,
                layer,
                target_kind,
                "entry_sha256 mismatch",
            ));
        }

        let mut gram = PackedTileCholesky::new_zeroed(expected_dim);
        let nt = gram.num_tile_blocks();
        let mut tile_idx = 0usize;
        for bj in 0..nt {
            let jb = (expected_dim - bj * NB).min(NB);
            for bi in bj..nt {
                let ib = (expected_dim - bi * NB).min(NB);
                let tile_slice = &raw[tile_idx * (COV_TILE_BYTES as usize)
                    ..(tile_idx + 1) * (COV_TILE_BYTES as usize)];
                let dst = gram.tile_mut(bi, bj);
                for r in 0..NB {
                    for c in 0..NB {
                        let off = (r * NB + c) * 8;
                        let bits = u64::from_le_bytes([
                            tile_slice[off],
                            tile_slice[off + 1],
                            tile_slice[off + 2],
                            tile_slice[off + 3],
                            tile_slice[off + 4],
                            tile_slice[off + 5],
                            tile_slice[off + 6],
                            tile_slice[off + 7],
                        ]);
                        let is_active = r < ib && c < jb && (bi != bj || c <= r);
                        if !is_active {
                            if bits != 0u64 {
                                return Err(cov_integrity_err(
                                    &self.path,
                                    layer,
                                    target_kind,
                                    "non-zero upper/padding bits",
                                ));
                            }
                            dst[r * NB + c] = 0.0_f64;
                        } else {
                            let val = f64::from_bits(bits);
                            if !val.is_finite() {
                                return Err(cov_integrity_err(
                                    &self.path,
                                    layer,
                                    target_kind,
                                    "non-finite lower-tri value",
                                ));
                            }
                            if bi == bj && r == c && val < 0.0 {
                                return Err(cov_integrity_err(
                                    &self.path,
                                    layer,
                                    target_kind,
                                    "negative diagonal entry",
                                ));
                            }
                            dst[r * NB + c] = val;
                        }
                    }
                }
                tile_idx += 1;
            }
        }
        let tr = packed_gram_trace_t0(&gram);
        if format!("{:016x}", tr.to_bits()) != entry.trace_f64_bits_hex {
            return Err(cov_integrity_err(
                &self.path,
                layer,
                target_kind,
                "trace_f64_bits_hex mismatch",
            ));
        }
        Ok(gram)
    }
}

fn parse_cov_header(
    root: &Json,
    path: &Path,
    payload_start: u64,
    file_len: u64,
) -> Result<CovHeader> {
    let bad = |reason: &str| cov_integrity_err(path, 0, "header", reason);
    let format = root
        .get("format")
        .and_then(Json::as_str)
        .filter(|&s| s == COV_JSON_FORMAT)
        .ok_or_else(|| bad("unsupported format"))?
        .to_string();
    let w0_sha256 = root
        .get("w0_sha256")
        .and_then(Json::as_str)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .ok_or_else(|| bad("invalid w0_sha256"))?
        .to_string();
    let corpus_sha256 = root
        .get("corpus_sha256")
        .and_then(Json::as_str)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        .ok_or_else(|| bad("invalid corpus_sha256"))?
        .to_string();
    let microbatch_tokens = root
        .get("microbatch_tokens")
        .and_then(Json::as_u64)
        .and_then(|u| usize::try_from(u).ok())
        .filter(|&m| m > 0)
        .ok_or_else(|| bad("invalid microbatch_tokens"))?;
    let tile_nb = root
        .get("tile_nb")
        .and_then(Json::as_u64)
        .and_then(|u| usize::try_from(u).ok())
        .filter(|&nb| nb == COV_TILE_NB)
        .ok_or_else(|| bad("invalid tile_nb"))?;
    let token_count = root
        .get("token_count")
        .and_then(Json::as_u64)
        .ok_or_else(|| bad("missing token_count"))?;
    let entries_arr = root
        .get("entries")
        .and_then(Json::as_array)
        .ok_or_else(|| bad("missing entries array"))?;

    let mut entries = Vec::with_capacity(entries_arr.len());
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(entries_arr.len());
    for item in entries_arr {
        let layer = item
            .get("layer")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| bad("entry missing layer"))?;
        let target_kind = item
            .get("target_kind")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("entry missing target_kind"))?
            .to_string();
        let ebad = |reason: &str| cov_integrity_err(path, layer, &target_kind, reason);
        let expert = match item.get("expert") {
            None | Some(Json::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| ebad("invalid expert"))?,
            ),
        };
        let algo_tag = item
            .get("algo_tag")
            .and_then(Json::as_str)
            .ok_or_else(|| ebad("missing algo_tag"))?
            .to_string();
        let dim = item
            .get("dim")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .filter(|&d| d > 0 && d <= COV_MAX_DIM)
            .ok_or_else(|| ebad("dim out of range"))?;
        let num_tiles = item
            .get("num_tiles")
            .and_then(Json::as_u64)
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| ebad("invalid num_tiles"))?;
        let exp_tiles = checked_num_tiles(dim).map_err(|_| ebad("tile count overflow"))?;
        if num_tiles != exp_tiles {
            return Err(ebad("num_tiles mismatch"));
        }
        let byte_offset = item
            .get("byte_offset")
            .and_then(Json::as_u64)
            .ok_or_else(|| ebad("missing byte_offset"))?;
        let byte_len = item
            .get("byte_len")
            .and_then(Json::as_u64)
            .ok_or_else(|| ebad("missing byte_len"))?;
        if byte_len != (num_tiles as u64) * COV_TILE_BYTES {
            return Err(ebad("byte_len mismatch"));
        }
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| ebad("byte range overflow"))?;
        if byte_offset < payload_start || end > file_len {
            return Err(ebad("byte range out of file bounds"));
        }
        let trace_val = item
            .get("trace_f64_bits_hex")
            .ok_or_else(|| ebad("missing trace_f64_bits_hex"))?;
        let _ = decode_f64_hex(trace_val).ok_or_else(|| ebad("invalid trace_f64_bits_hex"))?;
        let trace_f64_bits_hex = trace_val.as_str().unwrap_or_default().to_string();
        let entry_sha256 = item
            .get("entry_sha256")
            .and_then(Json::as_str)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
            .ok_or_else(|| ebad("invalid entry_sha256"))?
            .to_string();
        ranges.push((byte_offset, end));
        entries.push(CovEntryMeta {
            layer,
            target_kind,
            expert,
            algo_tag,
            dim,
            num_tiles,
            byte_offset,
            byte_len,
            trace_f64_bits_hex,
            entry_sha256,
        });
    }
    ranges.sort_unstable_by_key(|r| r.0);
    for w in ranges.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(bad("overlapping entry byte ranges"));
        }
    }
    let _ = encode_f64_hex;
    Ok(CovHeader {
        format,
        w0_sha256,
        corpus_sha256,
        microbatch_tokens,
        tile_nb,
        token_count,
        entries,
    })
}
