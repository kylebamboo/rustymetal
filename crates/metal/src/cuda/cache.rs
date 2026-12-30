//! Content-addressed PTX/CUBIN disk cache (zero external dependencies).
//!
//! Entries are keyed by a domain-separated SHA-256 digest of `(source, compile options, target
//! architecture, NVRTC version, artifact kind)` and stored with a 52-byte integrity header
//! (`RXCU` magic + version + kind + payload length + payload SHA-256). Writes use a temporary
//! sibling file + atomic exclusive rename via [`crate::dir_ops`], rejecting symlinks.

use crate::cuda::compile::{CompiledArtifact, CompiledArtifactKind};
use crate::sys::fs::{OpenNofollowOptions, create_dir_private, open_dir_nofollow as sys_open_dir_nofollow, open_nofollow};
use crate::sys::{open_dir_at_nofollow, rename_exclusive_at, unlink_at};
use crate::{Error, Result};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// On-disk header magic for cached PTX/CUBIN artifacts.
pub const CACHE_MAGIC: [u8; 4] = *b"RXCU";
/// Current on-disk cache format version.
pub const CACHE_VERSION: u32 = 1;
/// Fixed header size in bytes: `magic(4) + version(4) + kind(1) + reserved(3) + len(8) + sha256(32)`.
pub const CACHE_HEADER_BYTES: usize = 52;

const KEY_DOMAIN: &[u8] = b"rustymetal-cuda-ptx-cache-v1\0";
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------------------
// Minimal pure-Rust SHA-256 (FIPS 180-4)

const SHA256_IV: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self { state: SHA256_IV, buf: [0u8; 64], buf_len: 0, total_bytes: 0 }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
}

/// Compute a FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Cache key & on-disk record framing

/// Content-addressed key for a compiled PTX or CUBIN artifact.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PtxCacheKey {
    digest: [u8; 32],
    kind: CompiledArtifactKind,
}

impl PtxCacheKey {
    /// Derive a collision-resistant cache key from every input that affects compiled output.
    pub fn compute(
        source: &str,
        options: &[String],
        sm_arch: &str,
        nvrtc_version: (i32, i32),
        kind: CompiledArtifactKind,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(KEY_DOMAIN);
        h.update(&[kind.tag()]);
        h.update(&nvrtc_version.0.to_le_bytes());
        h.update(&nvrtc_version.1.to_le_bytes());
        h.update_len_prefixed(sm_arch.as_bytes());
        h.update(&(options.len() as u64).to_le_bytes());
        for opt in options {
            h.update_len_prefixed(opt.as_bytes());
        }
        h.update_len_prefixed(source.as_bytes());
        Self { digest: h.finalize(), kind }
    }

    pub fn digest_hex(&self) -> String {
        hex_encode(&self.digest)
    }

    pub fn kind(&self) -> CompiledArtifactKind {
        self.kind
    }

    pub fn file_name(&self) -> String {
        let ext = match self.kind {
            CompiledArtifactKind::Ptx => "ptx.rxcu",
            CompiledArtifactKind::Cubin => "cubin.rxcu",
        };
        format!("{}.{ext}", self.digest_hex())
    }
}

/// Encode an artifact payload into the versioned, checksummed on-disk record format.
pub fn encode_entry(kind: CompiledArtifactKind, payload: &[u8]) -> Vec<u8> {
    let checksum = sha256(payload);
    let mut out = Vec::with_capacity(CACHE_HEADER_BYTES + payload.len());
    out.extend_from_slice(&CACHE_MAGIC);
    out.extend_from_slice(&CACHE_VERSION.to_le_bytes());
    out.push(kind.tag());
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&checksum);
    out.extend_from_slice(payload);
    out
}

/// Decode and integrity-verify an on-disk cache record.
pub fn decode_entry(bytes: &[u8]) -> Result<(CompiledArtifactKind, Vec<u8>)> {
    if bytes.len() < CACHE_HEADER_BYTES {
        return Err(Error::Format(format!(
            "CUDA cache entry truncated: {} bytes < {CACHE_HEADER_BYTES}-byte header",
            bytes.len()
        )));
    }
    if bytes[0..4] != CACHE_MAGIC {
        return Err(Error::Format("CUDA cache entry has invalid magic".into()));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != CACHE_VERSION {
        return Err(Error::Format(format!(
            "unsupported CUDA cache version {version} (expected {CACHE_VERSION})"
        )));
    }
    let kind = CompiledArtifactKind::from_tag(bytes[8]).ok_or_else(|| {
        Error::Format(format!("invalid CUDA cache artifact kind tag {}", bytes[8]))
    })?;
    if bytes[9..12] != [0, 0, 0] {
        return Err(Error::Format("non-zero reserved bytes in CUDA cache header".into()));
    }
    let declared_len = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let payload = &bytes[CACHE_HEADER_BYTES..];
    if declared_len != payload.len() as u64 {
        return Err(Error::Format(format!(
            "CUDA cache payload length mismatch: header declares {declared_len}, got {}",
            payload.len()
        )));
    }
    let expected_hash = &bytes[20..52];
    let actual_hash = sha256(payload);
    if actual_hash != expected_hash {
        return Err(Error::Format("CUDA cache payload SHA-256 mismatch".into()));
    }
    Ok((kind, payload.to_vec()))
}

// ---------------------------------------------------------------------------------------
// Atomic, symlink-safe disk cache

/// Persistent content-addressed disk cache for compiled PTX and CUBIN artifacts.
#[derive(Clone, Debug)]
pub struct PtxCache {
    dir: PathBuf,
}

struct TempFileGuard<'a> {
    dir_fd: &'a File,
    name: CString,
    armed: bool,
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = unlink_at(self.dir_fd, &self.name);
        }
    }
}

fn open_dir_nofollow(dir: &Path) -> Result<File> {
    sys_open_dir_nofollow(dir)
        .map_err(|e| Error::Io(format!("open CUDA cache dir {}: {e}", dir.display())))
}

impl PtxCache {
    /// Open or create a private (`0o700`) cache rooted at `dir`, rejecting symlinks.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        if dir.as_os_str().is_empty() {
            return Err(Error::InvalidArgument("CUDA cache directory path is empty".into()));
        }
        match fs::symlink_metadata(&dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(Error::Io(format!(
                        "refusing symlink as CUDA cache directory: {}",
                        dir.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(Error::Io(format!(
                        "CUDA cache path is not a directory: {}",
                        dir.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                create_dir_private(&dir, true)
                    .map_err(|e| Error::Io(format!("create CUDA cache dir {}: {e}", dir.display())))?;
            }
            Err(e) => {
                return Err(Error::Io(format!("stat CUDA cache dir {}: {e}", dir.display())));
            }
        }
        // Re-verify the leaf directory without following symlinks.
        let _verified = open_dir_nofollow(&dir)?;
        if let (Some(parent), Some(leaf)) = (dir.parent(), dir.file_name())
            && !parent.as_os_str().is_empty()
            && let Some(leaf_str) = leaf.to_str()
            && let Ok(c_leaf) = CString::new(leaf_str)
            && let Ok(parent_fd) = open_dir_nofollow(parent)
        {
            open_dir_at_nofollow(&parent_fd, &c_leaf)
                .map_err(|e| Error::Io(format!("open CUDA cache dir {}: {e}", dir.display())))?;
        }
        Ok(Self { dir })
    }

    /// Resolve the default cache directory from `RUSTYMETAL_CUDA_CACHE_DIR`, `XDG_CACHE_HOME`,
    /// `$HOME/.cache/rustymetal/cuda-cache`, or a UID-scoped private temp directory.
    pub fn default_dir() -> PathBuf {
        if let Ok(custom) = std::env::var("RUSTYMETAL_CUDA_CACHE_DIR")
            && !custom.is_empty()
        {
            return PathBuf::from(custom);
        }
        #[cfg(windows)]
        {
            if let Ok(local) = std::env::var("LOCALAPPDATA")
                && !local.is_empty()
            {
                return PathBuf::from(local).join("rustymetal").join("cuda-cache");
            }
            if let Ok(profile) = std::env::var("USERPROFILE")
                && !profile.is_empty()
            {
                return PathBuf::from(profile).join(".cache").join("rustymetal").join("cuda-cache");
            }
            std::env::temp_dir().join("rustymetal-cuda-cache")
        }
        #[cfg(unix)]
        {
            if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
                && !xdg.is_empty()
            {
                return PathBuf::from(xdg).join("rustymetal").join("cuda-cache");
            }
            if let Ok(home) = std::env::var("HOME")
                && !home.is_empty()
            {
                return PathBuf::from(home).join(".cache").join("rustymetal").join("cuda-cache");
            }
            unsafe extern "C" {
                fn geteuid() -> u32;
            }
            // SAFETY: POSIX `geteuid()` takes no arguments and always succeeds.
            let uid = unsafe { geteuid() };
            std::env::temp_dir().join(format!("rustymetal-cuda-cache-{uid}"))
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Look up a cached artifact. Returns `Ok(None)` on cache miss, `Ok(Some(..))` on verified
    /// hit, and `Err(Error::Format(_))` if the on-disk entry is corrupted or has the wrong kind.
    pub fn get(&self, key: &PtxCacheKey) -> Result<Option<CompiledArtifact>> {
        let path = self.dir.join(key.file_name());
        let mut file = match open_nofollow(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(format!("open CUDA cache entry {}: {e}", path.display()))),
        };
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)
            .map_err(|e| Error::Io(format!("read CUDA cache entry {}: {e}", path.display())))?;
        let (kind, bytes) = decode_entry(&raw)?;
        if kind != key.kind() {
            return Err(Error::Format(format!(
                "CUDA cache kind mismatch: expected {:?}, got {kind:?}",
                key.kind()
            )));
        }
        Ok(Some(CompiledArtifact { kind, bytes, log: String::new() }))
    }

    /// Atomically persist an artifact under `key`. Concurrent duplicate puts succeed idempotently.
    pub fn put(&self, key: &PtxCacheKey, kind: CompiledArtifactKind, payload: &[u8]) -> Result<()> {
        if kind != key.kind() {
            return Err(Error::InvalidArgument(format!(
                "CUDA cache put kind mismatch: key is {:?}, artifact is {kind:?}",
                key.kind()
            )));
        }
        let encoded = encode_entry(kind, payload);
        let dir_fd = open_dir_nofollow(&self.dir)?;
        let final_name = key.file_name();
        let c_final = CString::new(final_name.as_str())
            .map_err(|_| Error::InvalidArgument("cache filename contains NUL".into()))?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".tmp-{}-{seq}.rxcu", std::process::id());
        let c_tmp = CString::new(tmp_name.as_str())
            .map_err(|_| Error::InvalidArgument("temp filename contains NUL".into()))?;
        let tmp_path = self.dir.join(&tmp_name);

        let mut tmp_file = OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| Error::Io(format!("create temp cache file {}: {e}", tmp_path.display())))?;
        let mut guard = TempFileGuard { dir_fd: &dir_fd, name: c_tmp, armed: true };
        tmp_file
            .write_all(&encoded)
            .and_then(|()| tmp_file.sync_all())
            .map_err(|e| Error::Io(format!("write temp cache file {}: {e}", tmp_path.display())))?;
        drop(tmp_file);

        match rename_exclusive_at(&dir_fd, &guard.name, &dir_fd, &c_final) {
            Ok(()) => {
                guard.armed = false;
                Ok(())
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                // Another writer published this exact content-addressed entry first; guard unlinks tmp.
                Ok(())
            }
            Err(e) => Err(Error::Io(format!("rename CUDA cache entry {final_name}: {e}"))),
        }
    }

    /// Fetch from cache or invoke `compile` on miss (and self-heal corrupted entries by
    /// overwriting them after recompiling).
    pub fn load_or_compile(
        &self,
        key: &PtxCacheKey,
        compile: impl FnOnce() -> Result<CompiledArtifact>,
    ) -> Result<CompiledArtifact> {
        match self.get(key) {
            Ok(Some(hit)) => return Ok(hit),
            Ok(None) => {}
            Err(Error::Format(_)) => {
                // Remove corrupted file so the freshly compiled replacement can be published.
                if let Ok(dir_fd) = open_dir_nofollow(&self.dir)
                    && let Ok(c_name) = CString::new(key.file_name())
                {
                    let _ = unlink_at(&dir_fd, &c_name);
                }
            }
            Err(e) => return Err(e),
        }
        let artifact = compile()?;
        self.put(key, artifact.kind, &artifact.bytes)?;
        Ok(artifact)
    }
}
