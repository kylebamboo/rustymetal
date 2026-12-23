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

pub(super) struct StagedGuard {
    tmps: Vec<PathBuf>,
}

impl StagedGuard {
    pub(super) fn new() -> Self {
        Self { tmps: Vec::new() }
    }

    pub(super) fn push(&mut self, p: PathBuf) {
        self.tmps.push(p);
    }

    pub(super) fn disarm(&mut self, p: &Path) {
        self.tmps.retain(|x| x != p);
    }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        for p in self.tmps.drain(..).rev() {
            let _ = std::fs::remove_file(&p);
        }
    }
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

pub(super) fn check_distinct_dirs(src_dir: &Path, out_dir: &Path) -> Result<(PathBuf, PathBuf)> {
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

fn stream_copy_staged(
    canon_src_file: &Path,
    tmp_path: &Path,
    guard: &mut StagedGuard,
    copy_buf: &mut [u8],
) -> Result<Option<PathBuf>> {
    let dst_file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW)
        .open(tmp_path)
    {
        Ok(f) => f,
        Err(ioe) if ioe.kind() == ErrorKind::AlreadyExists => return Ok(None),
        Err(ioe) => return Err(Error::Io(format!("{}: {ioe}", tmp_path.display()))),
    };
    guard.push(tmp_path.to_path_buf());
    let mut reader = File::open(canon_src_file)
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", canon_src_file.display())))?;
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
            .map_err(|ioe| Error::Io(format!("{}: {ioe}", tmp_path.display())))?;
    }
    writer
        .flush()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", tmp_path.display())))?;
    writer
        .get_ref()
        .sync_all()
        .map_err(|ioe| Error::Io(format!("{}: {ioe}", tmp_path.display())))?;
    Ok(Some(tmp_path.to_path_buf()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_cow_or_copy(
    canon_src_file: &Path,
    canon_out_dir: &Path,
    dst_dir_fd: &File,
    rand: &str,
    writable: bool,
    force_copy: bool,
    guard: &mut StagedGuard,
    copy_buf: &mut [u8],
) -> Result<PathBuf> {
    let src_md = std::fs::metadata(canon_src_file)
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    if !src_md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "{}: expected regular file",
            canon_src_file.display()
        )));
    }
    let src_file = File::open(canon_src_file)
        .map_err(|e| Error::Io(format!("{}: {e}", canon_src_file.display())))?;
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = format!(".rxwsp-eb-{rand}-{pid}-{seq}.tmp");
        let tmp_path = canon_out_dir.join(&fname);
        if force_copy {
            if let Some(p) = stream_copy_staged(canon_src_file, &tmp_path, guard, copy_buf)? {
                return Ok(p);
            }
            continue;
        }
        let c_fname = CString::new(fname.as_bytes())
            .map_err(|e| Error::InvalidArgument(format!("invalid tmp name: {e}")))?;
        match clone_file_exclusive(&src_file, dst_dir_fd, &c_fname) {
            Ok(()) => {
                guard.push(tmp_path.clone());
                let md = std::fs::symlink_metadata(&tmp_path)
                    .map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
                if !md.file_type().is_file() || md.file_type().is_symlink() {
                    return Err(Error::Io(format!(
                        "{}: cloned path is not a regular file",
                        tmp_path.display()
                    )));
                }
                if writable {
                    let mode = md.permissions().mode();
                    if mode & 0o200 == 0 {
                        std::fs::set_permissions(&tmp_path, Permissions::from_mode(mode | 0o200))
                            .map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
                    }
                }
                return Ok(tmp_path);
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS)
                ) =>
            {
                if let Some(p) = stream_copy_staged(canon_src_file, &tmp_path, guard, copy_buf)? {
                    return Ok(p);
                }
                continue;
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp_path.display()))),
        }
    }
    Err(Error::Io(format!(
        "{}: no free temporary file name",
        canon_out_dir.display()
    )))
}

pub(super) fn write_bytes_at_chunked(file: &File, path: &Path, mut offset: u64, bytes: &[u8]) -> Result<()> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    for chunk in bytes.chunks(STREAM_CHUNK_BYTES) {
        file.write_all_at(chunk, offset).map_err(io)?;
        offset = offset
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| Error::Io(format!("{}: write offset overflow", path.display())))?;
    }
    Ok(())
}

/// Exact single-`R_dt` (`BF16` / `F16` / `F32`) native float patcher matching `AddLowRank` `0-ULP`.
pub(super) fn patch_native_float_bytes(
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
