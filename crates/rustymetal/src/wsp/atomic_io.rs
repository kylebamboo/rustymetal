//! Crash-safe atomic file I/O and bounded readers shared across WSP state and cache files.
//!
//! Writes stage `.rxwsp-<tag>-<rand16>-<pid>-<seq>.tmp` via `O_NOFOLLOW | create_new` (`0o600`),
//! hold an RAII unlink guard, `flush()` + `sync_all()`, verify `(dev, ino)` (`still_ours`) and
//! non-symlink destination before `rename(2)`, and `fsync` the parent directory (warning on
//! `EPERM | EACCES | EINVAL | ENOTSUP`). Zero `unsafe`, zero external crates.

use crate::{Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// `<fcntl.h>` `O_NOFOLLOW` on macOS.
const O_NOFOLLOW: i32 = 0x0100;

/// Maximum byte size allowed for `session.json` and `--wsp-patch` files (`256 MiB`).
pub const MAX_WSP_JSON_BYTES: u64 = 256 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII unlink guard removing an unrenamed `.rxwsp-*.tmp` file on error or unwind.
struct TmpFileGuard {
    path: Option<PathBuf>,
}

impl TmpFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TmpFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn random_hex_16() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Read up to `limit` bytes from a regular file (following symlinks on read, rejecting
/// directories/FIFOs/sockets via `fstat` `is_file()`). Refuses files larger than `limit` bytes
/// with the pinned `InvalidArgument` error.
pub fn read_bounded_file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let file = File::open(path).map_err(io)?;
    let md = file.metadata().map_err(io)?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "{}: expected a regular file",
            path.display()
        )));
    }
    let cap = usize::try_from(md.len().min(limit)).unwrap_or(0);
    let mut buf = Vec::with_capacity(cap);
    let mut reader = file.take(limit.saturating_add(1));
    reader.read_to_end(&mut buf).map_err(io)?;
    if (buf.len() as u64) > limit {
        return Err(Error::InvalidArgument(format!(
            "WSP file {} exceeds maximum allowed size ({limit} bytes)",
            path.display()
        )));
    }
    Ok(buf)
}

/// Read a UTF-8 text file bounded by `limit` bytes via [`read_bounded_file`].
pub fn read_bounded_utf8(path: &Path, limit: u64) -> Result<String> {
    let bytes = read_bounded_file(path, limit)?;
    String::from_utf8(bytes)
        .map_err(|e| Error::Format(format!("{}: invalid UTF-8: {e}", path.display())))
}

fn resolve_for_alias_check(path: &Path) -> Option<PathBuf> {
    if let Ok(c) = std::fs::canonicalize(path) {
        return Some(c);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    loop {
        if let Ok(c) = std::fs::canonicalize(cur) {
            let mut out = c;
            for seg in tail.into_iter().rev() {
                out.push(seg);
            }
            return Some(out);
        }
        let fname = cur.file_name()?;
        tail.push(fname.to_os_string());
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => {
                let mut out = std::fs::canonicalize(".").ok()?;
                for seg in tail.into_iter().rev() {
                    out.push(seg);
                }
                return Some(out);
            }
        }
    }
}

fn paths_alias(dst: &Path, input: &Path) -> bool {
    if dst == input {
        return true;
    }
    if let (Ok(dm), Ok(im)) = (std::fs::symlink_metadata(dst), std::fs::metadata(input))
        && !dm.file_type().is_symlink()
        && (dm.dev(), dm.ino()) == (im.dev(), im.ino())
    {
        return true;
    }
    if let (Some(dc), Some(ic)) = (resolve_for_alias_check(dst), resolve_for_alias_check(input))
        && dc == ic
    {
        return true;
    }
    false
}

/// Pre-validate `dst` before running expensive forwards or writes: refuses existing symlinks,
/// non-regular files (directories/FIFOs), and aliases of any `active_inputs` path.
pub fn check_write_destination(dst: &Path, active_inputs: &[&Path]) -> Result<()> {
    match std::fs::symlink_metadata(dst) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.file_type().is_file() {
                return Err(Error::InvalidArgument(format!(
                    "refusing to write WSP state/cov to symlink or non-regular path: {}",
                    dst.display()
                )));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(Error::Io(format!("{}: {e}", dst.display()))),
    }
    for &inp in active_inputs {
        if paths_alias(dst, inp) {
            return Err(Error::InvalidArgument(format!(
                "refusing to overwrite active input file: {}",
                dst.display()
            )));
        }
    }
    Ok(())
}

/// Sync `parent` directory after atomic rename, emitting a pinned stderr warning and returning
/// `Ok(())` when the filesystem rejects directory fsync with `EPERM | EACCES | EINVAL | ENOTSUP`.
#[doc(hidden)]
pub fn sync_parent_dir_with<F>(parent: &Path, sync_fn: F) -> Result<Option<String>>
where
    F: FnOnce(&Path) -> std::io::Result<()>,
{
    match sync_fn(parent) {
        Ok(()) => Ok(None),
        Err(os_err)
            if matches!(os_err.raw_os_error(), Some(1 | 13 | 22 | 45))
                || matches!(
                    os_err.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::InvalidInput | ErrorKind::Unsupported
                ) =>
        {
            let warn = format!(
                "warning: wsp: parent directory fsync skipped for {}: {os_err} (file data synced and renamed atomically)",
                parent.display()
            );
            eprintln!("{warn}");
            Ok(Some(warn))
        }
        Err(os_err) => Err(Error::Io(format!("{}: {os_err}", parent.display()))),
    }
}

fn sync_parent_dir(parent: &Path) -> Result<()> {
    let _ = sync_parent_dir_with(parent, |dir| File::open(dir).and_then(|f| f.sync_all()))?;
    Ok(())
}

/// Atomically write `bytes` to `dst` via an exclusive `O_NOFOLLOW` `0o600` sibling temporary file
/// (`.rxwsp-<tag>-<rand16>-<pid>-<seq>.tmp`), RAII unlink guard, `flush()`, `sync_all()`,
/// `(dev, ino)` `still_ours` verification, `rename()`, and parent directory `fsync`.
pub fn write_atomic_file(
    dst: &Path,
    tag: &str,
    bytes: &[u8],
    active_inputs: &[&Path],
) -> Result<()> {
    check_write_destination(dst, active_inputs)?;
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    }

    let rand = random_hex_16();
    let pid = std::process::id();
    let mut opened: Option<(PathBuf, File)> = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".rxwsp-{tag}-{rand}-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(&tmp)
        {
            Ok(file) => {
                opened = Some((tmp, file));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp.display()))),
        }
    }
    let (tmp_path, mut file) = opened
        .ok_or_else(|| Error::Io(format!("{}: no free temporary file name", parent.display())))?;
    let mut guard = TmpFileGuard::new(tmp_path.clone());

    let io_tmp = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
    let open_md = file.metadata().map_err(io_tmp)?;
    let expected_id = (open_md.dev(), open_md.ino());

    file.write_all(bytes).map_err(io_tmp)?;
    file.flush().map_err(io_tmp)?;
    file.sync_all().map_err(io_tmp)?;
    drop(file);

    // Re-check destination and verify staged tmp is still our exact regular inode before rename.
    check_write_destination(dst, active_inputs)?;
    let cur_md = std::fs::symlink_metadata(&tmp_path).map_err(io_tmp)?;
    let still_ours = !cur_md.file_type().is_symlink()
        && cur_md.file_type().is_file()
        && (cur_md.dev(), cur_md.ino()) == expected_id;
    if !still_ours {
        guard.disarm();
        return Err(Error::Io(format!(
            "{}: staged temporary file changed before rename",
            tmp_path.display()
        )));
    }

    std::fs::rename(&tmp_path, dst).map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
    guard.disarm();
    sync_parent_dir(parent)?;
    Ok(())
}
