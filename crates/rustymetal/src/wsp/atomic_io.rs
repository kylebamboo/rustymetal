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

use kernels::metal::sys::{ERRNO_ENOTSUP, O_NOFOLLOW};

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
    let file = crate::filemap::open_file_nonblocking(path).map_err(io)?;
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
    use std::collections::VecDeque;
    use std::path::Component;

    enum Step {
        Cur,
        Parent,
        Seg(std::ffi::OsString),
    }

    const MAX_SYMLINK_HOPS: usize = 40;
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut queue = VecDeque::new();
    for c in abs.components() {
        match c {
            Component::Prefix(_) | Component::RootDir => {}
            Component::CurDir => queue.push_back(Step::Cur),
            Component::ParentDir => queue.push_back(Step::Parent),
            Component::Normal(s) => queue.push_back(Step::Seg(s.to_os_string())),
        }
    }
    let mut cur = PathBuf::from("/");
    let mut on_disk = true;
    let mut hops = 0usize;
    while let Some(step) = queue.pop_front() {
        match step {
            Step::Cur => {}
            Step::Parent => {
                if on_disk {
                    cur = std::fs::canonicalize(&cur).unwrap_or(cur);
                    cur.pop();
                } else {
                    cur.pop();
                    if std::fs::symlink_metadata(&cur).is_ok()
                        && let Ok(c) = std::fs::canonicalize(&cur)
                    {
                        cur = c;
                        on_disk = true;
                    }
                }
            }
            Step::Seg(seg) => {
                let next = cur.join(&seg);
                if !on_disk {
                    cur = next;
                    continue;
                }
                match std::fs::symlink_metadata(&next) {
                    Ok(md) if md.file_type().is_symlink() => {
                        hops += 1;
                        if hops > MAX_SYMLINK_HOPS {
                            return None;
                        }
                        let target = std::fs::read_link(&next).ok()?;
                        let mut front = Vec::new();
                        for c in target.components() {
                            match c {
                                Component::Prefix(_) | Component::RootDir => {
                                    cur = PathBuf::from("/");
                                    on_disk = true;
                                }
                                Component::CurDir => front.push(Step::Cur),
                                Component::ParentDir => front.push(Step::Parent),
                                Component::Normal(s) => {
                                    front.push(Step::Seg(s.to_os_string()));
                                }
                            }
                        }
                        for s in front.into_iter().rev() {
                            queue.push_front(s);
                        }
                    }
                    Ok(_) => {
                        cur = std::fs::canonicalize(&next).unwrap_or(next);
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        cur = next;
                        on_disk = false;
                    }
                    Err(_) => return None,
                }
            }
        }
    }
    Some(cur)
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
            if matches!(os_err.raw_os_error(), Some(1 | 13 | 22) | Some(ERRNO_ENOTSUP))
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
