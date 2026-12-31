//! Path canonicalization, `O_NOFOLLOW` temporary file/symlink creation, and RAII [`StagedGuard`]
//! cleanup for [`super::save_patched_safetensors`].

use crate::{Error, Result};
use kernels::metal::sys::fs::{
    OpenNofollowOptions, is_clone_fallback_err, open_dir_nofollow, path_file_id,
};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, OsString};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum symlink hops resolved when canonicalizing `out_dir`.
const MAX_LINKS: usize = 32;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII cleanup guard for staged `.rxst-*.tmp` files/symlinks and pre-commit renamed shards.
pub(in crate::finetune::export) struct StagedGuard<'a> {
    check_path: &'a dyn Fn(&Path) -> Result<()>,
    tmp_paths: Vec<PathBuf>,
    pre_commit_dsts: Vec<PathBuf>,
}

impl<'a> StagedGuard<'a> {
    pub(in crate::finetune::export) fn new(check_path: &'a dyn Fn(&Path) -> Result<()>) -> Self {
        Self { check_path, tmp_paths: Vec::new(), pre_commit_dsts: Vec::new() }
    }

    pub(super) fn check_path(&self, path: &Path) -> Result<()> {
        (self.check_path)(path)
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

impl Drop for StagedGuard<'_> {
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
        guard.check_path(&tmp)?;
        match OpenNofollowOptions::new()
            .write(true)
            .create_new(true)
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

/// Outcome of attempting an atomic APFS CoW clone of a touched source shard into `out_dir`.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::finetune::export) enum CowStageOutcome {
    Cloned(PathBuf),
    FallbackToStream,
}

/// Attempt to stage an exclusive APFS CoW clone of `canon_src` in `out_dir` using `clone_fn`
/// (production passes [`kernels::metal::sys::clone_file_exclusive`]). Falls back to streaming
/// (`CowStageOutcome::FallbackToStream`) ONLY on `EPERM | EACCES | EXDEV | EINVAL | ENOTSUP | ENOSYS`
/// (`1 | 13 | 18 | 22 | 45 | 78`) or `EPERM | EACCES` opening `out_dir`.
pub(in crate::finetune::export) fn stage_cow_clone_with<F>(
    out_dir: &Path,
    target_name: &str,
    rand: &str,
    canon_src: &Path,
    guard: &mut StagedGuard,
    mut clone_fn: F,
) -> Result<CowStageOutcome>
where
    F: FnMut(&File, &File, &CStr) -> std::io::Result<()>,
{
    let src_file =
        File::open(canon_src).map_err(|e| Error::Io(format!("{}: {e}", canon_src.display())))?;
    let out_dir_fd = match open_dir_nofollow(out_dir) {
        Ok(f) => f,
        Err(e)
            if matches!(e.raw_os_error(), Some(1 | 13))
                || e.kind() == ErrorKind::PermissionDenied =>
        {
            return Ok(CowStageOutcome::FallbackToStream);
        }
        Err(e) => return Err(Error::Io(format!("{}: {e}", out_dir.display()))),
    };
    let tag = tag_hex(target_name);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = format!(".rxst-{tag}-{rand}-{pid}-{seq}.tmp");
        let c_fname = CString::new(fname.as_bytes()).map_err(|e| {
            Error::InvalidArgument(format!("invalid temporary file name {fname:?}: {e}"))
        })?;
        let tmp = out_dir.join(&fname);
        guard.check_path(&tmp)?;
        match clone_fn(&src_file, &out_dir_fd, &c_fname) {
            Ok(()) => {
                guard.push_tmp(tmp.clone());
                let md = std::fs::symlink_metadata(&tmp)
                    .map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?;
                if !md.file_type().is_file() || md.file_type().is_symlink() {
                    return Err(Error::Io(format!(
                        "{}: cloned temporary path is not a regular file",
                        tmp.display()
                    )));
                }
                return Ok(CowStageOutcome::Cloned(tmp));
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) if is_clone_fallback_err(&e) => {
                return Ok(CowStageOutcome::FallbackToStream);
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp.display()))),
        }
    }
    Err(Error::Io(format!("{}: no free temporary file name", out_dir.display())))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::finetune::export) fn stage_cow_clone(
    out_dir: &Path,
    target_name: &str,
    rand: &str,
    canon_src: &Path,
    guard: &mut StagedGuard,
) -> Result<CowStageOutcome> {
    stage_cow_clone_with(
        out_dir,
        target_name,
        rand,
        canon_src,
        guard,
        kernels::metal::sys::clone_file_exclusive,
    )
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
        guard.check_path(&tmp)?;
        match symlink_fn(canon_src, &tmp) {
            Ok(()) => {
                guard.push_tmp(tmp.clone());
                return Ok(tmp);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(os_err) if os_err.kind() == ErrorKind::Unsupported => {
                return Err(Error::Unsupported(
                    "exporting symbolic links is unsupported on Windows".into(),
                ));
            }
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
    let src_id = path_file_id(&canon_src)
        .map_err(|e| Error::Io(format!("{}: {e}", src_dir.display())))?;
    let canon_out = resolve_out_dir_path(out_dir)?;
    let same_ino = path_file_id(&canon_out).ok().is_some_and(|id| id == src_id);
    if canon_out == canon_src || same_ino {
        return Err(Error::InvalidArgument(format!(
            "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
            out_dir.display(),
            src_dir.display()
        )));
    }
    Ok((canon_src, canon_out))
}
