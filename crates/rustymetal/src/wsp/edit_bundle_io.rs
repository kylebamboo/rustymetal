//! Path canonicalization, APFS CoW staging (`clone_file_exclusive`), index discovery, and native
//! float byte patching helpers for [`super::patch_safetensors_dir_from_edit_bundle`].

use crate::json::{self, Json};
use crate::safetensors::parse_header_from_file;
use crate::{Dtype, Error, Result};
use kernels::metal::sys::{ERRNO_ENOSYS, ERRNO_ENOTSUP, O_NOFOLLOW, clone_file_exclusive};
use reference::mxfp8::{Mxfp8FeedbackAudit, patch_bf16_in_place};
use reference::ops::sqrt_f64;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ffi::{CString, OsString};
use std::fs::{File, OpenOptions, Permissions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::ops::Range;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const STREAM_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_SYMLINK_HOPS: usize = 40;
const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_SHARD_FILE: &str = "model.safetensors";

static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct StagedDirGuard {
    dir: Option<PathBuf>,
}

impl StagedDirGuard {
    pub(super) fn new(dir: PathBuf) -> Self {
        Self { dir: Some(dir) }
    }

    pub(super) fn disarm(&mut self) {
        self.dir = None;
    }
}

impl Drop for StagedDirGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.dir.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

pub(super) fn split_publish_target(out_dir: &Path, resolved_out: &Path) -> Result<(PathBuf, OsString)> {
    if out_dir.as_os_str().is_empty() {
        return Err(Error::InvalidArgument("out_dir must not be empty".into()));
    }
    if let Some(name) = out_dir.file_name() {
        let parent = out_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return Ok((parent.to_path_buf(), name.to_os_string()));
    }
    let Some(name) = resolved_out.file_name() else {
        return Err(Error::InvalidArgument(format!(
            "refusing invalid output directory: {}",
            out_dir.display()
        )));
    };
    let Some(parent) = resolved_out.parent() else {
        return Err(Error::InvalidArgument(format!(
            "refusing invalid output directory: {}",
            out_dir.display()
        )));
    };
    Ok((parent.to_path_buf(), name.to_os_string()))
}

pub(in crate::wsp) fn validate_publish_target(target_path: &Path, display_out: &Path) -> Result<()> {
    match std::fs::symlink_metadata(target_path) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.file_type().is_dir() {
                return Err(Error::InvalidArgument(format!(
                    "refusing to overwrite existing symlink or non-directory out_dir: {}",
                    display_out.display()
                )));
            }
            let mut entries = std::fs::read_dir(target_path)
                .map_err(|e| Error::Io(format!("{}: {e}", display_out.display())))?;
            if entries.next().is_some() {
                return Err(Error::InvalidArgument(format!(
                    "refusing to overwrite non-empty out_dir: {}",
                    display_out.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::Io(format!("{}: {e}", display_out.display()))),
    }
}

pub(super) fn create_stage_dir(
    canon_parent: &Path,
    rand: &str,
) -> Result<(StagedDirGuard, PathBuf, File, (u64, u64))> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!(".rxwsp-eb-stage-{rand}-{pid}-{seq}.tmp");
        let stage_path = canon_parent.join(&name);
        match std::fs::create_dir(&stage_path) {
            Ok(()) => {
                let mut guard = StagedDirGuard::new(stage_path.clone());
                let md = std::fs::symlink_metadata(&stage_path)
                    .map_err(|e| Error::Io(format!("{}: {e}", stage_path.display())))?;
                if md.file_type().is_symlink() || !md.file_type().is_dir() {
                    guard.disarm();
                    return Err(Error::Io(format!(
                        "{}: staged directory is not a regular directory",
                        stage_path.display()
                    )));
                }
                let stage_id = (md.dev(), md.ino());
                let dir_fd = OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NOFOLLOW)
                    .open(&stage_path)
                    .map_err(|e| Error::Io(format!("{}: {e}", stage_path.display())))?;
                let fd_md = dir_fd
                    .metadata()
                    .map_err(|e| Error::Io(format!("{}: {e}", stage_path.display())))?;
                if (fd_md.dev(), fd_md.ino()) != stage_id {
                    guard.disarm();
                    return Err(Error::Io(format!(
                        "{}: staged directory changed after creation",
                        stage_path.display()
                    )));
                }
                return Ok((guard, stage_path, dir_fd, stage_id));
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", stage_path.display()))),
        }
    }
    Err(Error::Io(format!(
        "{}: no free temporary staging directory name",
        canon_parent.display()
    )))
}

pub(super) fn sync_staged_file(path: &Path, writable: bool) -> Result<()> {
    let mut opts = OpenOptions::new();
    if writable {
        opts.write(true);
    } else {
        opts.read(true);
    }
    let f = opts
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    f.sync_all()
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(())
}

pub(super) fn validate_sidecar_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name == "."
        || name == ".."
    {
        return Err(Error::InvalidArgument(format!(
            "invalid staged sidecar filename: {name:?}"
        )));
    }
    Ok(())
}

pub(super) fn stage_sidecar_file(
    stage_dir: &Path,
    name: &str,
    bytes: &[u8],
    replace_staged_aux: bool,
) -> Result<()> {
    let dst = stage_dir.join(name);
    if replace_staged_aux {
        std::fs::remove_file(&dst)
            .map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW)
        .open(&dst)
        .map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
    let io_dst = |e: std::io::Error| Error::Io(format!("{}: {e}", dst.display()));
    file.write_all(bytes).map_err(io_dst)?;
    file.flush().map_err(io_dst)?;
    file.sync_all().map_err(io_dst)?;
    Ok(())
}

pub(super) fn stage_all_sidecars(
    stage_dir: &Path,
    sidecars: &[(String, Vec<u8>)],
    shard_names: &std::collections::BTreeMap<String, PathBuf>,
    staged_aux_names: &BTreeSet<String>,
) -> Result<()> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (name, bytes) in sidecars {
        validate_sidecar_name(name)?;
        if shard_names.contains_key(name) {
            return Err(Error::InvalidArgument(format!(
                "sidecar filename {name:?} collides with checkpoint shard"
            )));
        }
        if !seen.insert(name.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "duplicate staged sidecar filename: {name:?}"
            )));
        }
        stage_sidecar_file(stage_dir, name, bytes, staged_aux_names.contains(name.as_str()))?;
    }
    Ok(())
}

pub(super) fn publish_stage_dir(
    stage_guard: &mut StagedDirGuard,
    stage_dir: &Path,
    stage_id: (u64, u64),
    publish_target: &Path,
    display_out: &Path,
) -> Result<()> {
    let cur_md = std::fs::symlink_metadata(stage_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", stage_dir.display())))?;
    let still_ours = !cur_md.file_type().is_symlink()
        && cur_md.file_type().is_dir()
        && (cur_md.dev(), cur_md.ino()) == stage_id;
    if !still_ours {
        stage_guard.disarm();
        return Err(Error::Io(format!(
            "{}: staged directory changed before publish",
            stage_dir.display()
        )));
    }
    validate_publish_target(publish_target, display_out)?;
    std::fs::rename(stage_dir, publish_target)
        .map_err(|e| Error::Io(format!("{}: {e}", display_out.display())))?;
    stage_guard.disarm();
    Ok(())
}

pub(super) fn random_hex_16() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(in crate::wsp::edit_bundle) fn resolve_path_no_create(path: &Path) -> Result<PathBuf> {
    enum Step {
        Cur,
        Parent,
        Seg(OsString),
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?
            .join(path)
    };
    let mut q = VecDeque::new();
    for c in abs.components() {
        match c {
            Component::Prefix(_) | Component::RootDir => {}
            Component::CurDir => q.push_back(Step::Cur),
            Component::ParentDir => q.push_back(Step::Parent),
            Component::Normal(s) => q.push_back(Step::Seg(s.to_os_string())),
        }
    }
    let (mut cur, mut on_disk, mut hops) = (PathBuf::from("/"), true, 0usize);
    while let Some(step) = q.pop_front() {
        match step {
            Step::Cur => {}
            Step::Parent => {
                if on_disk {
                    cur = std::fs::canonicalize(&cur)
                        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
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
                            return Err(Error::Io(format!(
                                "{}: too many levels of symbolic links",
                                path.display()
                            )));
                        }
                        let target = std::fs::read_link(&next)
                            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
                        let mut front = Vec::new();
                        for c in target.components() {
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
                            q.push_front(s);
                        }
                    }
                    Ok(_) => cur = std::fs::canonicalize(&next).unwrap_or(next),
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        cur = next;
                        on_disk = false;
                    }
                    Err(e) => return Err(Error::Io(format!("{}: {e}", path.display()))),
                }
            }
        }
    }
    Ok(cur)
}

pub(in crate::wsp) fn check_distinct_dirs(src_dir: &Path, out_dir: &Path) -> Result<(PathBuf, PathBuf)> {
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
    let resolved_out = resolve_path_no_create(out_dir)?;
    let same_ino = std::fs::metadata(&resolved_out)
        .ok()
        .is_some_and(|m| (m.dev(), m.ino()) == (src_md.dev(), src_md.ino()));
    if resolved_out == canon_src || same_ino {
        return Err(Error::InvalidArgument(format!(
            "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
            out_dir.display(),
            src_dir.display()
        )));
    }
    Ok((canon_src, resolved_out))
}

fn validate_shard_rel_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name == "."
        || name == ".."
        || !name.ends_with(".safetensors")
    {
        return Err(Error::Format(format!(
            "invalid safetensors shard filename in index: {name:?}"
        )));
    }
    Ok(())
}

pub(in crate::wsp::edit_bundle) fn read_config_num_layers(src_dir: &Path) -> Option<usize> {
    let p = src_dir.join("config.json");
    let raw = std::fs::read_to_string(&p).ok()?;
    let j = json::parse(&raw).ok()?;
    let n = j
        .get("text_config")
        .and_then(|tc| tc.get("num_hidden_layers"))
        .or_else(|| j.get("num_hidden_layers"))
        .and_then(Json::as_u64)?;
    usize::try_from(n).ok()
}

pub(in crate::wsp::edit_bundle) fn read_config_weight_block_size(
    src_dir: &Path,
) -> Result<Option<(usize, usize)>> {
    let p = src_dir.join("config.json");
    let raw = match std::fs::read_to_string(&p) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Io(format!("{}: {e}", p.display()))),
    };
    let j = json::parse(&raw).map_err(|e| Error::Format(format!("{}: {e}", p.display())))?;
    config_weight_block_size(&j, &p)
}

pub(in crate::wsp) fn config_weight_block_size(j: &Json, p: &Path) -> Result<Option<(usize, usize)>> {
    let qcfg = j
        .get("text_config")
        .and_then(|tc| tc.get("quantization_config").or_else(|| tc.get("quantization")))
        .or_else(|| j.get("quantization_config"))
        .or_else(|| j.get("quantization"));
    let Some(wbs) = qcfg.and_then(|q| q.get("weight_block_size")) else {
        return Ok(None);
    };
    if wbs.is_null() {
        return Ok(None);
    }
    let arr = wbs.as_array().ok_or_else(|| {
        Error::Format(format!(
            "{}: quantization_config.weight_block_size must be a 2-element positive integer array",
            p.display()
        ))
    })?;
    if arr.len() != 2 {
        return Err(Error::Format(format!(
            "{}: quantization_config.weight_block_size must have 2 elements, got {}",
            p.display(),
            arr.len()
        )));
    }
    let bm = arr[0]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            Error::Format(format!(
                "{}: quantization_config.weight_block_size[0] must be a positive integer",
                p.display()
            ))
        })?;
    let bn = arr[1]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            Error::Format(format!(
                "{}: quantization_config.weight_block_size[1] must be a positive integer",
                p.display()
            ))
        })?;
    Ok(Some((bm, bn)))
}

pub(in crate::wsp::edit_bundle) fn detect_loop_layers_from_config(src_dir: &Path) -> Option<Range<usize>> {
    let raw = std::fs::read_to_string(src_dir.join("config.json")).ok()?;
    let j = json::parse(&raw).ok()?;
    let root = j.get("text_config").unwrap_or(&j);
    let start = root.get("loop_start_layer").and_then(Json::as_u64)?;
    let end = root.get("loop_end_layer").and_then(Json::as_u64)?;
    let (s, e) = (usize::try_from(start).ok()?, usize::try_from(end).ok()?);
    (s <= e).then_some(s..e)
}

pub(in crate::wsp::edit_bundle) fn discover_shards_and_map(src_dir: &Path) -> Result<(Vec<String>, HashMap<String, String>)> {
    let idx_path = src_dir.join(INDEX_FILE);
    if idx_path.is_file() {
        let raw = std::fs::read_to_string(&idx_path)
            .map_err(|e| Error::Io(format!("{}: {e}", idx_path.display())))?;
        let j = json::parse(&raw)
            .map_err(|e| Error::Format(format!("{}: {e}", idx_path.display())))?;
        let wm = j
            .get("weight_map")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Format(format!("{}: missing weight_map object", idx_path.display())))?;
        let mut map = HashMap::with_capacity(wm.len());
        let mut shard_set = BTreeSet::new();
        for (tensor, shard_val) in wm {
            let shard = shard_val.as_str().ok_or_else(|| {
                Error::Format(format!("{}: non-string shard for {tensor:?}", idx_path.display()))
            })?;
            validate_shard_rel_name(shard)?;
            shard_set.insert(shard.to_string());
            map.insert(tensor.clone(), shard.to_string());
        }
        if shard_set.is_empty() {
            return Err(Error::Format(format!("{}: empty weight_map", idx_path.display())));
        }
        return Ok((shard_set.into_iter().collect(), map));
    }
    let single = src_dir.join(SINGLE_SHARD_FILE);
    if single.is_file() {
        let (_, tensors, _) = parse_header_from_file(&single)?;
        let mut map = HashMap::with_capacity(tensors.len());
        for t in tensors {
            map.insert(t.name, SINGLE_SHARD_FILE.to_string());
        }
        return Ok((vec![SINGLE_SHARD_FILE.to_string()], map));
    }
    Err(Error::InvalidArgument(format!(
        "{}: neither {INDEX_FILE} nor {SINGLE_SHARD_FILE} found",
        src_dir.display()
    )))
}

fn stream_copy_exclusive(
    mut reader: &File,
    canon_src_file: &Path,
    dst_path: &Path,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let dst_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW)
        .open(dst_path)
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    let mut writer = BufWriter::with_capacity(STREAM_CHUNK_BYTES, dst_file);
    loop {
        let n = reader
            .read(copy_buf)
            .map_err(|ioe| Error::Io(format!("{}: {ioe}", canon_src_file.display())))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&copy_buf[..n])
            .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    }
    writer
        .flush()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    writer
        .get_ref()
        .sync_all()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", dst_path.display())))?;
    Ok(dst_path.to_path_buf())
}

pub(super) fn stage_file_cow_or_copy(
    canon_src_file: &Path,
    stage_dir: &Path,
    stage_dir_fd: &File,
    rel_name: &str,
    writable: bool,
    force_copy: bool,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let src_file = crate::filemap::open_file_nonblocking(canon_src_file)
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    let src_md = src_file.metadata()
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    if !src_md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "{}: expected regular file",
            canon_src_file.display()
        )));
    }
    let dst_path = stage_dir.join(rel_name);
    if force_copy {
        return stream_copy_exclusive(&src_file, canon_src_file, &dst_path, copy_buf);
    }
    let c_fname = CString::new(rel_name.as_bytes())
        .map_err(|e| Error::InvalidArgument(format!("invalid staged filename {rel_name:?}: {e}")))?;
    match clone_file_exclusive(&src_file, stage_dir_fd, &c_fname) {
        Ok(()) => {
            let md = std::fs::symlink_metadata(&dst_path)
                .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
            if !md.file_type().is_file() || md.file_type().is_symlink() {
                return Err(Error::Io(format!(
                    "{}: cloned path is not a regular file",
                    dst_path.display()
                )));
            }
            if writable {
                let mode = md.permissions().mode();
                if mode & 0o200 == 0 {
                    std::fs::set_permissions(&dst_path, Permissions::from_mode(mode | 0o200))
                        .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
                }
            } else {
                sync_staged_file(&dst_path, false)?;
            }
            Ok(dst_path)
        }
        Err(e) => {
            eprintln!("{}", cow_copy_warning(canon_src_file, &dst_path, &e)?);
            stream_copy_exclusive(&src_file, canon_src_file, &dst_path, copy_buf)
        }
    }
}

fn cow_copy_warning(src: &Path, staged: &Path, err: &std::io::Error) -> Result<String> {
    if matches!(err.raw_os_error(), Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS)) {
        Ok(format!("warning: wsp: APFS CoW clone unavailable for {} ({err}); falling back to streaming copy", src.display()))
    } else {
        Err(Error::Io(format!("{}: {err}", staged.display())))
    }
}

#[cfg(test)]
#[test]
fn cow_clone_fallback_errno_allowlist_and_terminal_errors() {
    let src = Path::new("model/shard.safetensors");
    let staged = Path::new("stage/shard.safetensors");
    for errno in [1, 13, 18, 22, ERRNO_ENOTSUP, ERRNO_ENOSYS] {
        let err = std::io::Error::from_raw_os_error(errno);
        assert_eq!(
            cow_copy_warning(src, staged, &err).ok(),
            Some(format!("warning: wsp: APFS CoW clone unavailable for model/shard.safetensors ({err}); falling back to streaming copy"))
        );
    }
    for errno in [5, 28] { // EIO, ENOSPC.
        let err = std::io::Error::from_raw_os_error(errno);
        assert!(matches!(
            cow_copy_warning(src, staged, &err),
            Err(Error::Io(message)) if message == format!("stage/shard.safetensors: {err}")
        ));
    }
}

pub(super) fn write_staged_tensor_bytes(path: &Path, mut offset: u64, bytes: &[u8]) -> Result<()> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let file = OpenOptions::new()
        .write(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(io)?;
    for chunk in bytes.chunks(STREAM_CHUNK_BYTES) {
        file.write_all_at(chunk, offset).map_err(io)?;
        offset = offset
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| Error::Io(format!("{}: write offset overflow", path.display())))?;
    }
    Ok(())
}

/// Exact single-`R_dt` (`BF16` / `F16` / `F32`) native float patcher matching `AddLowRank` `0-ULP`.
pub(in crate::wsp) fn patch_native_float_bytes(
    dt: Dtype,
    w_bytes: &mut [u8],
    m: usize,
    n: usize,
    p_scaled: &[f64],
    q_f64: &[f64],
    r: usize,
) -> Result<Mxfp8FeedbackAudit> {
    if dt == Dtype::BF16 {
        let mut words: Vec<u16> = w_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let audit = patch_bf16_in_place(&mut words, m, n, p_scaled, q_f64, r, 1)
            .map_err(|e| Error::InvalidArgument(format!("BF16 patch failed: {e}")))?;
        for (dst, &w) in w_bytes.as_chunks_mut::<2>().0.iter_mut().zip(&words) {
            *dst = w.to_le_bytes();
        }
        return Ok(audit);
    }

    let esize = dt.size();
    let mut num_total = 0.0_f64;
    let mut den_total = 0.0_f64;
    let mut err_sq = 0.0_f64;
    let mut orig_sq = 0.0_f64;

    for i in 0..m {
        let p_row = &p_scaled[i * r..(i + 1) * r];
        for j in 0..n {
            let off = (i * n + j) * esize;
            let orig_bits = if esize == 4 {
                u32::from_le_bytes([w_bytes[off], w_bytes[off + 1], w_bytes[off + 2], w_bytes[off + 3]])
            } else {
                u32::from(u16::from_le_bytes([w_bytes[off], w_bytes[off + 1]]))
            };
            let w_old = f64::from(dt.load(orig_bits));
            if !w_old.is_finite() {
                return Err(Error::Format("native float weight contains non-finite value".into()));
            }
            let q_row = &q_f64[j * r..(j + 1) * r];
            let mut delta = 0.0_f64;
            for a in 0..r {
                delta += p_row[a] * q_row[a];
            }
            let w_new = w_old + delta;
            let wf = w_new as f32;
            if !w_new.is_finite() || !wf.is_finite() {
                return Err(Error::Format("non-finite updated native float weight".into()));
            }
            let stored = dt.store(wf);
            let w_hat = f64::from(dt.load(stored));
            if !w_hat.is_finite() {
                return Err(Error::Format("non-finite native float reload".into()));
            }
            if esize == 4 {
                w_bytes[off..off + 4].copy_from_slice(&stored.to_le_bytes());
            } else {
                w_bytes[off..off + 2].copy_from_slice(&(stored as u16).to_le_bytes());
            }
            let actual = w_hat - w_old;
            num_total += actual * delta;
            den_total += delta * delta;
            let e = actual - delta;
            err_sq += e * e;
            orig_sq += w_old * w_old;
        }
    }

    let gain = if den_total > 0.0 { num_total / den_total } else { 1.0 };
    let rel_err = if den_total > 0.0 { sqrt_f64(err_sq) / sqrt_f64(den_total) } else { 0.0 };
    let n_elems = (m * n) as f64;
    let orth_rms = if n_elems > 0.0 { sqrt_f64(err_sq / n_elems) } else { 0.0 };
    let orig_rms = if n_elems > 0.0 { sqrt_f64(orig_sq / n_elems) } else { 0.0 };
    Ok(Mxfp8FeedbackAudit {
        target_gain_min: gain,
        target_gain_max: gain,
        gain_ratio: gain,
        subspace_rel_err: rel_err,
        blocks_bumped: 0,
        total_blocks: 0,
        orth_rms_delta: orth_rms,
        orth_noise_rel_rms: if orig_rms > 0.0 { orth_rms / orig_rms } else { 0.0 },
    })
}
