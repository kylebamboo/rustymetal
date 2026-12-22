//! Path canonicalization, `O_NOFOLLOW` temporary file/symlink creation, and RAII [`StagedGuard`]
//! cleanup for [`super::save_patched_safetensors`].

use crate::{Error, Result};
use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// `<fcntl.h>` `O_NOFOLLOW` on macOS.
const O_NOFOLLOW: i32 = 0x0100;
/// Maximum symlink hops resolved when canonicalizing `out_dir`.
const MAX_LINKS: usize = 32;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup guard for staged `.rxst-*.tmp` files/symlinks and pre-commit renamed shards.
pub(in crate::finetune::export) struct StagedGuard {
    tmp_paths: Vec<PathBuf>,
    pre_commit_dsts: Vec<PathBuf>,
}

impl StagedGuard {
    pub(in crate::finetune::export) fn new() -> Self {
        Self { tmp_paths: Vec::new(), pre_commit_dsts: Vec::new() }
    }

    pub(super) fn push_tmp(&mut self, p: PathBuf) {
        self.tmp_paths.push(p);
    }

    pub(super) fn disarm_tmp(&mut self, p: &Path) {
        self.tmp_paths.retain(|x| x != p);
    }

    pub(super) fn record_pre_commit_dst(&mut self, dst: PathBuf) {
        self.pre_commit_dsts.push(dst);
    }

    pub(super) fn mark_weights_committed(&mut self) {
        self.pre_commit_dsts.clear();
    }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        for p in self.tmp_paths.drain(..).rev() {
            let _ = std::fs::remove_file(&p);
        }
        for dst in self.pre_commit_dsts.drain(..).rev() {
            let _ = std::fs::remove_file(&dst);
        }
    }
}

pub(super) fn random_hex() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn tag_hex(name: &str) -> String {
    crate::sha256::sha256(name.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub(in crate::finetune::export) fn open_staged_file(
    out_dir: &Path,
    target_name: &str,
    rand: &str,
    guard: &mut StagedGuard,
) -> Result<(PathBuf, File)> {
    let tag = tag_hex(target_name);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = out_dir.join(format!(".rxst-{tag}-{rand}-{pid}-{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW)
            .open(&tmp)
        {
            Ok(file) => {
                guard.push_tmp(tmp.clone());
                return Ok((tmp, file));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp.display()))),
        }
    }
    Err(Error::Io(format!("{}: no free temporary file name", out_dir.display())))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::finetune::export) fn stage_symlink_with<F>(
    out_dir: &Path,
    target_name: &str,
    rand: &str,
    canon_src: &Path,
    dst_for_err: &Path,
    is_shard: bool,
    guard: &mut StagedGuard,
    mut symlink_fn: F,
) -> Result<PathBuf>
where
    F: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let tag = tag_hex(target_name);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = out_dir.join(format!(".rxst-{tag}-{rand}-{pid}-{seq}.tmp"));
        match symlink_fn(canon_src, &tmp) {
            Ok(()) => {
                guard.push_tmp(tmp.clone());
                return Ok(tmp);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(os_err) => {
                let kind = if is_shard { "untouched shard" } else { "metadata file" };
                return Err(Error::Io(format!(
                    "{}: failed to symlink {kind} {}: {os_err} (pass --copy-shards to copy instead)",
                    dst_for_err.display(),
                    canon_src.display()
                )));
            }
        }
    }
    Err(Error::Io(format!("{}: no free temporary symlink name", out_dir.display())))
}

/// Resolve `out_dir` to its canonical target path without touching disk: follows existing
/// symlinks (including dangling ones) up to `MAX_LINKS` hops and normalizes non-existent tail
/// components so `src_dir/sub/..` resolves to `canon(src_dir)` even when `sub` does not exist.
fn resolve_out_dir_path(out_dir: &Path) -> Result<PathBuf> {
    #[derive(Clone)]
    enum Step {
        Cur,
        Parent,
        Seg(OsString),
    }
    let abs = if out_dir.is_absolute() {
        out_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?
            .join(out_dir)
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
    let mut links = 0usize;
    while let Some(step) = queue.pop_front() {
        match step {
            Step::Cur => {}
            Step::Parent => {
                if on_disk {
                    cur = std::fs::canonicalize(&cur)
                        .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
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
                        links += 1;
                        if links > MAX_LINKS {
                            return Err(Error::Io(format!(
                                "{}: too many levels of symbolic links",
                                out_dir.display()
                            )));
                        }
                        let link = std::fs::read_link(&next)
                            .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
                        let mut front = Vec::new();
                        for c in link.components() {
                            match c {
                                Component::Prefix(_) | Component::RootDir => {
                                    cur = PathBuf::from("/");
                                    on_disk = true;
                                }
                                Component::CurDir => front.push(Step::Cur),
                                Component::ParentDir => front.push(Step::Parent),
                                Component::Normal(s) => front.push(Step::Seg(s.to_os_string())),
                            }
                        }
                        for s in front.into_iter().rev() {
                            queue.push_front(s);
                        }
                    }
                    Ok(_) => {
                        cur = std::fs::canonicalize(&next).unwrap_or(next);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        cur = next;
                        on_disk = false;
                    }
                    Err(e) => return Err(Error::Io(format!("{}: {e}", out_dir.display()))),
                }
            }
        }
    }
    Ok(cur)
}

/// Canonicalize `src_dir` and resolve `out_dir`, refusing equal canonical paths or matching
/// `(dev, ino)` with the pinned `InvalidArgument` refusal before any mutation.
#[doc(hidden)]
pub fn check_patched_export_dirs(src_dir: &Path, out_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    if !src_dir.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            src_dir.display()
        )));
    }
    let canon_src = std::fs::canonicalize(src_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?;
    let src_md = std::fs::metadata(&canon_src)
        .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?;
    let canon_out = resolve_out_dir_path(out_dir)?;
    let same_ino = std::fs::metadata(&canon_out)
        .ok()
        .is_some_and(|m| (m.dev(), m.ino()) == (src_md.dev(), src_md.ino()));
    if canon_out == canon_src || same_ino {
        return Err(Error::InvalidArgument(format!(
            "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
            out_dir.display(),
            src_dir.display()
        )));
    }
    Ok((canon_src, canon_out))
}
