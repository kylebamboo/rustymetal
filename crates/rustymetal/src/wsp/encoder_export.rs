#![forbid(unsafe_code)]
//! Zero-`unsafe` APFS CoW GGUF float-patch exporter for edited [`EncoderWspModel`] checkpoints
//! (`GemmaEncoderModel` and `T5EncoderModel`, including `F32 -> F16` narrow-back for T5 weights
//! promoted from on-disk `F16` per `t5.rs:300-315`).

use super::EncoderEditSession;
use super::encoder_ops::resolve_encoder_target_by_key;
use super::super::gguf_export::CowGgufExportSummary;
use super::super::ops::TargetKey;
use crate::alloc::Storage;
use crate::gguf::{Header, header_usize, parse_header_from_open_file};
use crate::nn::encoder_wsp::feed_gguf_header_provenance;
use crate::nn::{EncoderWspArch, EncoderWspModel, EncoderWspTargetKind};
use crate::sha256::Sha256;
use crate::{Dtype, Error, Result};
use kernels::metal::sys::{ERRNO_ENOSYS, ERRNO_ENOTSUP, O_NOFOLLOW};
use std::collections::{BTreeSet, HashSet};
use std::ffi::CString;
use std::fs::{File, Metadata, OpenOptions, Permissions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const CHUNK_BYTES: usize = 8 * 1024 * 1024;
static ENC_PARTIAL_SEQ: AtomicU64 = AtomicU64::new(0);

struct StagedGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
    armed: bool,
}

impl StagedGuard {
    fn new(path: PathBuf, md: &Metadata) -> Self { Self { path, dev: md.dev(), ino: md.ino(), armed: true } }
    fn still_ours(&self) -> bool {
        std::fs::symlink_metadata(&self.path).is_ok_and(|md| md.dev() == self.dev && md.ino() == self.ino)
    }
    fn disarm(&mut self) { self.armed = false; }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        if self.armed && self.still_ours() { let _ = std::fs::remove_file(&self.path); }
    }
}

struct EncoderPatchSpan {
    name: String,
    file_off: u64,
    w_byte_off: usize,
    elem_count: usize,
    storage: Arc<Storage>,
    narrow_f32_to_f16: bool,
    disk_bytes: usize,
}

fn is_cow_fallback_errno(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS))
}

fn random_hex() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn encoder_gguf_tensor_name(arch: EncoderWspArch, key: TargetKey) -> Result<String> {
    match (arch, key) {
        (EncoderWspArch::Gemma, TargetKey::AttnOut(l)) => Ok(format!("blk.{l}.attn_output.weight")),
        (EncoderWspArch::Gemma, TargetKey::DenseMlp(l)) => Ok(format!("blk.{l}.ffn_down.weight")),
        (EncoderWspArch::T5, TargetKey::AttnOut(l)) => Ok(format!("enc.blk.{l}.attn_o.weight")),
        (EncoderWspArch::T5, TargetKey::DenseMlp(l)) => Ok(format!("enc.blk.{l}.ffn_down.weight")),
        _ => Err(Error::Unsupported(format!("save_patched_encoder_gguf_cow: unsupported encoder target {key:?}"))),
    }
}

fn check_encoder_gguf_arch<M: EncoderWspModel>(model: &M, header: &Header) -> Result<()> {
    let arch = header
        .metadata
        .iter()
        .rev()
        .find(|(k, _)| k == "general.architecture")
        .and_then(|(_, v)| v.as_str())
        .ok_or_else(|| Error::Format("save_patched_encoder_gguf_cow: missing general.architecture".into()))?;
    let ok = match model.wsp_arch() {
        EncoderWspArch::Gemma => arch == "gemma-embedding",
        EncoderWspArch::T5 => matches!(arch, "t5encoder" | "t5"),
        EncoderWspArch::Bert => false,
    };
    if !ok {
        return Err(Error::Unsupported(format!(
            "save_patched_encoder_gguf_cow: GGUF general.architecture {arch:?} does not match {}",
            model.wsp_arch_name()
        )));
    }
    Ok(())
}

fn narrow_f32_chunk_to_f16(name: &str, done: usize, f32_bits: &[u32], out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    for (i, &bits) in f32_bits.iter().enumerate() {
        let v = f32::from_bits(bits);
        let h = reference::fp::f32_to_f16(v);
        if !v.is_finite() || !reference::fp::f16_to_f32(h).is_finite() {
            return Err(Error::Format(format!(
                "save_patched_encoder_gguf_cow: tensor {name:?} element {} ({v}) overflows F16 range or is non-finite during narrow-back",
                done + i
            )));
        }
        out.extend_from_slice(&h.to_le_bytes());
    }
    Ok(())
}

fn precheck_narrow_f32_to_f16(sp: &EncoderPatchSpan) -> Result<()> {
    let chunk_elems = (CHUNK_BYTES / 4).max(1);
    let mut f32_buf = vec![0u32; chunk_elems.min(sp.elem_count).max(1)];
    let mut scratch = Vec::with_capacity(f32_buf.len() * 2);
    let mut done = 0usize;
    while done < sp.elem_count {
        let take = (sp.elem_count - done).min(f32_buf.len());
        sp.storage.buffer().read::<u32>(sp.w_byte_off + done * 4, &mut f32_buf[..take])?;
        narrow_f32_chunk_to_f16(&sp.name, done, &f32_buf[..take], &mut scratch)?;
        done += take;
    }
    Ok(())
}

fn write_narrowed_f16_span(file: &File, sp: &EncoderPatchSpan, io_staged: impl Fn(std::io::Error) -> Error) -> Result<u64> {
    let chunk_elems = (CHUNK_BYTES / 4).max(1);
    let mut f32_buf = vec![0u32; chunk_elems.min(sp.elem_count).max(1)];
    let mut f16_bytes = Vec::with_capacity(f32_buf.len() * 2);
    let mut done = 0usize;
    let mut f_off = sp.file_off;
    let mut written = 0u64;
    while done < sp.elem_count {
        let take = (sp.elem_count - done).min(f32_buf.len());
        sp.storage.buffer().read::<u32>(sp.w_byte_off + done * 4, &mut f32_buf[..take])?;
        narrow_f32_chunk_to_f16(&sp.name, done, &f32_buf[..take], &mut f16_bytes)?;
        file.write_all_at(&f16_bytes, f_off).map_err(&io_staged)?;
        f_off += f16_bytes.len() as u64;
        written += f16_bytes.len() as u64;
        done += take;
    }
    Ok(written)
}

fn stream_copy_8mib(src: &mut File, src_path: &Path, expected_len: u64, dst: &mut File, dst_path: &Path, buf: &mut [u8]) -> Result<()> {
    src.seek(SeekFrom::Start(0)).map_err(|e| Error::Io(format!("{}: {e}", src_path.display())))?;
    let mut copied = 0u64;
    loop {
        let n = src.read(buf).map_err(|e| Error::Io(format!("{}: {e}", src_path.display())))?;
        if n == 0 { break; }
        dst.write_all(&buf[..n]).map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
        copied += n as u64;
    }
    if copied != expected_len {
        return Err(Error::Io(format!("{}: source length changed during copy ({copied} != {expected_len})", src_path.display())));
    }
    Ok(())
}

fn open_and_validate_export_paths(base_gguf: &Path, out_gguf: &Path) -> Result<(PathBuf, File, PathBuf, PathBuf)> {
    let base_canon = std::fs::canonicalize(base_gguf).map_err(|e| Error::Io(format!("{}: {e}", base_gguf.display())))?;
    let src_file = crate::filemap::open_file_nonblocking(&base_canon).map_err(|e| Error::Io(format!("{}: {e}", base_canon.display())))?;
    let base_md = src_file.metadata().map_err(|e| Error::Io(format!("{}: {e}", base_canon.display())))?;
    if out_gguf.to_string_lossy().ends_with('/') {
        return Err(Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: out_gguf ({}) is a directory, expected a file path", out_gguf.display())));
    }
    let out_parent_raw = out_gguf.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let out_fname = out_gguf.file_name().ok_or_else(|| Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: out_gguf ({}) has no file name", out_gguf.display())))?;
    let out_parent = std::fs::canonicalize(out_parent_raw).map_err(|e| Error::Io(format!("{}: {e}", out_parent_raw.display())))?;
    if !out_parent.is_dir() {
        return Err(Error::Io(format!("{}: parent directory does not exist", out_gguf.display())));
    }
    let out_resolved = out_parent.join(out_fname);
    if let Ok(md) = std::fs::symlink_metadata(&out_resolved) && md.file_type().is_symlink() {
        return Err(Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: refusing symlink out_gguf ({})", out_gguf.display())));
    }
    if let Ok(out_md) = std::fs::metadata(&out_resolved) {
        if out_md.is_dir() {
            return Err(Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: out_gguf ({}) is a directory, expected a file path", out_gguf.display())));
        }
        if base_md.dev() == out_md.dev() && base_md.ino() == out_md.ino() {
            return Err(Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: refusing in-place overwrite: out_gguf ({}) resolves to base_gguf ({})", out_gguf.display(), base_gguf.display())));
        }
    }
    if out_resolved == base_canon {
        return Err(Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: refusing in-place overwrite: out_gguf ({}) resolves to base_gguf ({})", out_gguf.display(), base_gguf.display())));
    }
    Ok((base_canon, src_file, out_parent, out_resolved))
}

fn collect_encoder_spans<M: EncoderWspModel>(
    header: &Header, src_len: u64, model: &M, session: &EncoderEditSession,
) -> Result<(Vec<EncoderPatchSpan>, usize)> {
    let split_count = header_usize(header, "split.count")?;
    let split_no = header_usize(header, "split.no")?;
    if split_count == Some(0) {
        return Err(Error::Format("GGUF metadata: split.count must be positive".into()));
    }
    if let (Some(no), Some(c)) = (split_no, split_count) && no >= c {
        return Err(Error::Format(format!("GGUF metadata: split.no {no} >= split.count {c}")));
    }
    if let Some(c) = split_count.filter(|&c| c > 1) {
        return Err(Error::Unsupported(format!("save_patched_encoder_gguf_cow: multi-shard split GGUF ({c} shards) is not supported")));
    }
    if let Some(no) = split_no.filter(|&n| n > 0) {
        return Err(Error::Unsupported(format!("save_patched_encoder_gguf_cow: multi-shard split GGUF (split.no {no}) is not supported")));
    }
    check_encoder_gguf_arch(model, header)?;
    let expected_prov = model.wsp_gguf_provenance().ok_or_else(|| {
        Error::InvalidArgument("save_patched_encoder_gguf_cow: model was not loaded from a GGUF checkpoint (missing GGUF provenance)".into())
    })?;
    let mut prov_hasher = Sha256::new();
    feed_gguf_header_provenance(header, |b| prov_hasher.update(b));
    if prov_hasher.finalize() != expected_prov {
        return Err(Error::InvalidArgument("save_patched_encoder_gguf_cow: base_gguf header provenance does not match the loaded encoder checkpoint".into()));
    }
    let data_start = header.data_start;
    let touched: BTreeSet<TargetKey> = session.applied_edits().iter().map(|e| e.target).collect();
    let mut spans = Vec::with_capacity(touched.len());
    let mut patched_names = HashSet::new();

    for key in touched {
        let name = encoder_gguf_tensor_name(model.wsp_arch(), key)?;
        let kind = match key {
            TargetKey::AttnOut(_) => EncoderWspTargetKind::AttnOut,
            TargetKey::DenseMlp(_) => EncoderWspTargetKind::DenseMlp,
            _ => return Err(Error::Unsupported(format!("save_patched_encoder_gguf_cow: unsupported target {key:?}"))),
        };
        let (w, _rows, _in_f, src_dt) = resolve_encoder_target_by_key(model, key)?;
        let t = header.tensors.iter().find(|t| t.name == name).ok_or_else(|| {
            Error::Format(format!("save_patched_encoder_gguf_cow: tensor {name:?} not found in GGUF"))
        })?;
        let expected_ty_id = model.wsp_target_gguf_type_id(key.layer(), kind).ok_or_else(|| {
            Error::InvalidArgument(format!("save_patched_encoder_gguf_cow: missing recorded GGUF type for {name:?}"))
        })?;
        if t.ty.id() != expected_ty_id {
            return Err(Error::InvalidArgument(format!(
                "save_patched_encoder_gguf_cow: GGUF tensor {name:?} type id {} != loaded checkpoint type id {expected_ty_id}",
                t.ty.id()
            )));
        }
        let dt = w.dtype();
        let disk_dt = t.ty.dtype().ok_or_else(|| {
            Error::Unsupported(format!(
                "save_patched_encoder_gguf_cow: GGUF tensor {name:?} is quantized ({}), expected float",
                t.ty.name()
            ))
        })?;
        let narrow_f32_to_f16 = if disk_dt == dt {
            false
        } else if model.wsp_arch() == EncoderWspArch::T5 && disk_dt == Dtype::F16 && dt == Dtype::F32 && src_dt == Some(Dtype::F16) {
            true
        } else {
            return Err(Error::Unsupported(format!(
                "save_patched_encoder_gguf_cow: GGUF tensor {name:?} is {}, incompatible with edited weight {dt:?}",
                t.ty.name()
            )));
        };
        if t.shape() != w.shape() {
            return Err(Error::Format(format!(
                "save_patched_encoder_gguf_cow: GGUF tensor {name:?} shape {:?} != weight shape {:?}",
                t.shape(), w.shape()
            )));
        }
        if !w.is_row_major() {
            return Err(Error::Unsupported(format!("save_patched_encoder_gguf_cow: weight {name:?} is not row-major")));
        }
        let storage = w.storage().ok_or_else(|| {
            Error::Unsupported(format!("save_patched_encoder_gguf_cow: weight {name:?} is not materialized"))
        })?;
        let elem_count = w.size();
        let disk_bytes = elem_count.checked_mul(disk_dt.size()).ok_or_else(|| {
            Error::Format(format!("save_patched_encoder_gguf_cow: tensor {name:?} byte size overflow"))
        })?;
        if disk_bytes != t.nbytes {
            return Err(Error::Format(format!(
                "save_patched_encoder_gguf_cow: tensor {name:?} byte length {disk_bytes} != GGUF {}",
                t.nbytes
            )));
        }
        let file_off = data_start.checked_add(t.offset).and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| Error::Format(format!("save_patched_encoder_gguf_cow: tensor {name:?} offset overflow")))?;
        if file_off.checked_add(disk_bytes as u64).is_none_or(|end| end > src_len) {
            return Err(Error::Format(format!("save_patched_encoder_gguf_cow: tensor {name:?} exceeds file length {src_len}")));
        }
        let w_byte_off = w.offset().checked_mul(dt.size())
            .ok_or_else(|| Error::Format(format!("save_patched_encoder_gguf_cow: buffer offset overflow for {name:?}")))?;
        let mem_bytes = elem_count.checked_mul(dt.size())
            .ok_or_else(|| Error::Format(format!("save_patched_encoder_gguf_cow: mem byte overflow for {name:?}")))?;
        if w_byte_off.checked_add(mem_bytes).is_none_or(|end| end > storage.buffer().len()) {
            return Err(Error::Format(format!("save_patched_encoder_gguf_cow: weight span exceeds buffer length for {name:?}")));
        }
        let sp = EncoderPatchSpan {
            name: name.clone(), file_off, w_byte_off, elem_count, storage, narrow_f32_to_f16, disk_bytes,
        };
        if narrow_f32_to_f16 {
            precheck_narrow_f32_to_f16(&sp)?;
        }
        patched_names.insert(name);
        spans.push(sp);
    }
    Ok((spans, patched_names.len()))
}

/// Export an edited single-file encoder GGUF (`gemma-embedding` or `t5encoder`/`t5`) via APFS CoW
/// clone + targeted byte-span patching. Preserves original on-disk `F16` dtype on T5 weights that
/// were promoted to `F32` in memory (`t5.rs:300-315`) by narrowing `F32 -> F16` with finite/range
/// verification before atomic publication.
pub fn save_patched_encoder_gguf_cow<M: EncoderWspModel>(
    base_gguf: &Path, out_gguf: &Path, model: &M, session: &EncoderEditSession,
) -> Result<CowGgufExportSummary> {
    save_patched_encoder_gguf_cow_with_hook(base_gguf, out_gguf, model, session, false, None)
}

#[doc(hidden)]
pub fn save_patched_encoder_gguf_cow_with_hook<M: EncoderWspModel>(
    base_gguf: &Path,
    out_gguf: &Path,
    model: &M,
    session: &EncoderEditSession,
    force_stream_fallback: bool,
    on_after_validate: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<CowGgufExportSummary> {
    session.verify_model(model)?;
    let (base_canon, mut src_file, out_parent, out_resolved) = open_and_validate_export_paths(base_gguf, out_gguf)?;
    let (header, src_len) = parse_header_from_open_file(&mut src_file, &base_canon)?;
    let (spans, tensors_patched) = collect_encoder_spans(&header, src_len, model, session)?;
    if let Some(hook) = on_after_validate {
        hook()?;
    }

    let out_dir_fd = File::open(&out_parent);
    let rand16 = random_hex();
    let pid = std::process::id();
    let mut scratch = vec![0u8; CHUNK_BYTES];
    let mut staged_opt: Option<(PathBuf, StagedGuard, bool)> = None;

    for _ in 0..64 {
        let seq = ENC_PARTIAL_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = format!(".rxwsp-enc-{rand16}-{pid}-{seq}.partial");
        let staged = out_parent.join(&fname);
        let cow_attempt: std::io::Result<()> = if force_stream_fallback {
            Err(std::io::Error::from_raw_os_error(ERRNO_ENOTSUP))
        } else {
            match &out_dir_fd {
                Ok(dir_fd) => {
                    let c_fname = CString::new(fname.as_bytes()).map_err(|e| {
                        Error::InvalidArgument(format!("invalid partial file name {fname:?}: {e}"))
                    })?;
                    kernels::metal::sys::clone_file_exclusive(&src_file, dir_fd, &c_fname)
                }
                Err(e) if is_cow_fallback_errno(e) => Err(std::io::Error::from_raw_os_error(e.raw_os_error().unwrap_or(13))),
                Err(e) => return Err(Error::Io(format!("{}: {e}", out_parent.display()))),
            }
        };
        match cow_attempt {
            Ok(()) => {
                let md = std::fs::symlink_metadata(&staged).map_err(|e| Error::Io(format!("{}: {e}", staged.display())))?;
                let guard = StagedGuard::new(staged.clone(), &md);
                if !md.file_type().is_file() || md.file_type().is_symlink() {
                    return Err(Error::Io(format!("{}: cloned partial is not a regular file", staged.display())));
                }
                if md.len() != src_len {
                    return Err(Error::Io(format!("{}: cloned partial length {} != {src_len}", staged.display(), md.len())));
                }
                staged_opt = Some((staged, guard, true));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(os_err) if is_cow_fallback_errno(&os_err) => {
                eprintln!(
                    "warning: save_patched_encoder_gguf_cow: APFS CoW clone unavailable ({os_err}); falling back to 8 MiB streaming copy"
                );
                let mut f = match OpenOptions::new().write(true).create_new(true).custom_flags(O_NOFOLLOW).open(&staged) {
                    Ok(f) => f,
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(Error::Io(format!("{}: {e}", staged.display()))),
                };
                let md = f.metadata().map_err(|e| Error::Io(format!("{}: {e}", staged.display())))?;
                let guard = StagedGuard::new(staged.clone(), &md);
                stream_copy_8mib(&mut src_file, &base_canon, src_len, &mut f, &staged, &mut scratch)?;
                drop(f);
                staged_opt = Some((staged, guard, false));
                break;
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", staged.display()))),
        }
    }

    let (staged, mut guard, used_cow) = staged_opt
        .ok_or_else(|| Error::Io(format!("{}: no free partial file name", out_parent.display())))?;
    drop(src_file);
    drop(out_dir_fd);

    let io_staged = |e: std::io::Error| Error::Io(format!("{}: {e}", staged.display()));
    let mode = std::fs::symlink_metadata(&staged).map_err(io_staged)?.mode();
    if mode & 0o200 == 0 {
        std::fs::set_permissions(&staged, Permissions::from_mode(mode | 0o200)).map_err(io_staged)?;
    }
    let file = OpenOptions::new().read(true).write(true).custom_flags(O_NOFOLLOW).open(&staged).map_err(io_staged)?;
    if !guard.still_ours() {
        return Err(Error::Io(format!("{}: staged partial was replaced", staged.display())));
    }

    let mut bytes_written = 0u64;
    for sp in &spans {
        if sp.narrow_f32_to_f16 {
            bytes_written += write_narrowed_f16_span(&file, sp, io_staged)?;
        } else {
            let mut rem = sp.disk_bytes;
            let mut w_off = sp.w_byte_off;
            let mut f_off = sp.file_off;
            while rem > 0 {
                let take = rem.min(scratch.len());
                sp.storage.buffer().read::<u8>(w_off, &mut scratch[..take])?;
                file.write_all_at(&scratch[..take], f_off).map_err(io_staged)?;
                w_off += take;
                f_off += take as u64;
                rem -= take;
                bytes_written += take as u64;
            }
        }
    }
    file.sync_all().map_err(io_staged)?;
    drop(file);
    if !guard.still_ours() {
        return Err(Error::Io(format!("{}: staged partial was replaced before publish", staged.display())));
    }
    std::fs::rename(&staged, &out_resolved).map_err(|e| {
        Error::Io(format!("{} -> {}: {e}", staged.display(), out_resolved.display()))
    })?;
    guard.disarm();
    if let Ok(dir_fd) = File::open(&out_parent) {
        let _ = dir_fd.sync_all();
    }

    Ok(CowGgufExportSummary { used_cow, bytes_written, tensors_patched })
}
