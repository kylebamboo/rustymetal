#![forbid(unsafe_code)]
//! Zero-`unsafe` APFS CoW GGUF float-patch exporter (`docs/FP_CONTRACT_WSP.md` §9.5).
//!
//! Clones a single-file base `.gguf` into a staged `.partial` file in `out_gguf`'s parent
//! directory via [`kernels::metal::sys::clone_file_exclusive`] (`CLONE_NOFOLLOW_ANY`), falling
//! back to an `8 MiB` `create_new | O_NOFOLLOW` streaming copy ONLY on
//! `errno 1 | 13 | 18 | 22 | 45 | 78` with a stderr warning. Patches ONLY the touched float
//! tensor byte spans (`F32`/`F16`/`BF16`, `w.dtype() == src_dt`) via `FileExt::write_all_at`
//! in `<= 8 MiB` chunks, calls `sync_all()`, verifies `still_ours()`, and commits via atomic
//! `fs::rename`.

use super::ops::{TargetKey, resolve_target_slice};
use super::session::WeightEditSession;
use crate::alloc::Storage;
use crate::gguf::Gguf;
use crate::nn::{LlamaModel, Mixer};
use crate::{Device, Error, Result};
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::ffi::{CStr, CString, OsString};
use std::fs::{File, Metadata, OpenOptions, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use kernels::metal::sys::{ERRNO_ENOSYS, ERRNO_ENOTSUP, O_NOFOLLOW};
/// Maximum symlink hops resolved when canonicalizing `out_gguf`.
const MAX_LINKS: usize = 32;
/// Streaming copy & `write_all_at` chunk size (`8 MiB`).
const CHUNK_BYTES: usize = 8 * 1024 * 1024;

static PARTIAL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Summary returned by [`save_patched_gguf_cow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CowGgufExportSummary {
    pub used_cow: bool,
    pub bytes_written: u64,
    pub tensors_patched: usize,
}

struct StagedGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
    armed: bool,
}

impl StagedGuard {
    fn new(path: PathBuf, md: &Metadata) -> Self {
        Self { path, dev: md.dev(), ino: md.ino(), armed: true }
    }

    fn still_ours(&self) -> bool {
        std::fs::symlink_metadata(&self.path)
            .is_ok_and(|md| md.dev() == self.dev && md.ino() == self.ino)
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagedGuard {
    fn drop(&mut self) {
        if self.armed && self.still_ours() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn same_file(a: &Metadata, b: &Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino()
}

fn random_hex() -> String {
    let mut b = [0u8; 8];
    if File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        b = (t as u64 ^ (u64::from(std::process::id()) << 32)).to_le_bytes();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn tag8_hex(name: &str) -> String {
    crate::sha256::sha256(name.as_bytes())[..4]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Resolve `path` to its canonical target path without touching disk: follows existing symlinks
/// (including dangling ones) up to `MAX_LINKS` hops and normalizes non-existent tail components.
fn resolve_out_path(path: &Path) -> Result<PathBuf> {
    #[derive(Clone)]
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
                        links += 1;
                        if links > MAX_LINKS {
                            return Err(Error::Io(format!(
                                "{}: too many levels of symbolic links",
                                path.display()
                            )));
                        }
                        let link = std::fs::read_link(&next)
                            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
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
                    Ok(_) => cur = next,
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

const SSM_OUT_RETILE_ERR: &str =
    "save_patched_gguf_cow: GGUF ssm_out re-tiling requires un-tiled linear_attn.out_proj shape [D, Hv*Dv]";

#[derive(Clone, Copy)]
struct SsmOutRetile {
    rows: usize,
    hk: usize,
    hv: usize,
    dv: usize,
    elem_bytes: usize,
}

struct PatchSpan {
    file_off: u64,
    w_byte_off: usize,
    span_bytes: usize,
    storage: Arc<Storage>,
    retile: Option<SsmOutRetile>,
}

fn retile_ssm_out_rows(src: &[u8], dst: &mut [u8], chunk_rows: usize, rt: SsmOutRetile) {
    let head_bytes = rt.dv * rt.elem_bytes;
    let row_bytes = rt.hv * head_bytes;
    let r = rt.hv / rt.hk;
    for rr in 0..chunk_rows {
        let srow = &src[rr * row_bytes..(rr + 1) * row_bytes];
        let drow = &mut dst[rr * row_bytes..(rr + 1) * row_bytes];
        for h in 0..rt.hv {
            let dst_h = (h % r) * rt.hk + (h / r);
            drow[dst_h * head_bytes..(dst_h + 1) * head_bytes]
                .copy_from_slice(&srow[h * head_bytes..(h + 1) * head_bytes]);
        }
    }
}

fn write_retiled_ssm_out(
    file: &File,
    sp: &PatchSpan,
    rt: SsmOutRetile,
    scratch: &mut [u8],
    io_staged: impl Fn(std::io::Error) -> Error,
) -> Result<u64> {
    let row_bytes = rt.hv * rt.dv * rt.elem_bytes;
    let half = scratch.len() / 2;
    let mut row_done = 0usize;
    let mut w_off = sp.w_byte_off;
    let mut f_off = sp.file_off;
    let mut written = 0u64;
    if row_bytes <= half {
        let rows_per_chunk = half / row_bytes;
        let (raw_buf, tiled_buf) = scratch.split_at_mut(half);
        while row_done < rt.rows {
            let chunk_rows = (rt.rows - row_done).min(rows_per_chunk);
            let chunk_bytes = chunk_rows * row_bytes;
            sp.storage.buffer().read::<u8>(w_off, &mut raw_buf[..chunk_bytes])?;
            retile_ssm_out_rows(&raw_buf[..chunk_bytes], &mut tiled_buf[..chunk_bytes], chunk_rows, rt);
            file.write_all_at(&tiled_buf[..chunk_bytes], f_off).map_err(&io_staged)?;
            w_off += chunk_bytes;
            f_off += chunk_bytes as u64;
            row_done += chunk_rows;
            written += chunk_bytes as u64;
        }
    } else {
        let mut raw_row = vec![0u8; row_bytes];
        let mut tiled_row = vec![0u8; row_bytes];
        while row_done < rt.rows {
            sp.storage.buffer().read::<u8>(w_off, &mut raw_row)?;
            retile_ssm_out_rows(&raw_row, &mut tiled_row, 1, rt);
            file.write_all_at(&tiled_row, f_off).map_err(&io_staged)?;
            w_off += row_bytes;
            f_off += row_bytes as u64;
            row_done += 1;
            written += row_bytes as u64;
        }
    }
    Ok(written)
}

fn is_cow_fallback_errno(err: &std::io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(1 | 13 | 18 | 22) | Some(ERRNO_ENOTSUP) | Some(ERRNO_ENOSYS)
    )
}

fn stream_copy_8mib(src_path: &Path, dst: &mut File, dst_path: &Path, buf: &mut [u8]) -> Result<()> {
    let mut src =
        File::open(src_path).map_err(|e| Error::Io(format!("{}: {e}", src_path.display())))?;
    loop {
        let n = src
            .read(buf)
            .map_err(|e| Error::Io(format!("{}: {e}", src_path.display())))?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])
            .map_err(|e| Error::Io(format!("{}: {e}", dst_path.display())))?;
    }
    Ok(())
}

/// Export an edited single-file GGUF by APFS CoW-cloning `base_gguf` and patching only the
/// touched float tensor byte spans from `model` recorded in `session`.
pub fn save_patched_gguf_cow(
    base_gguf: &Path,
    out_gguf: &Path,
    model: &LlamaModel,
    session: &WeightEditSession,
) -> Result<CowGgufExportSummary> {
    save_patched_gguf_cow_with(
        base_gguf,
        out_gguf,
        model,
        session,
        kernels::metal::sys::clone_file_exclusive,
        |_| Ok(()),
    )
}

/// Test-injectable implementation of [`save_patched_gguf_cow`] allowing fault injection on the
/// clone primitive (`EXDEV` fallback) and pre-rename partial check (swapped partial `#24b`).
#[doc(hidden)]
pub fn save_patched_gguf_cow_with<C, H>(
    base_gguf: &Path,
    out_gguf: &Path,
    model: &LlamaModel,
    session: &WeightEditSession,
    mut clone_fn: C,
    mut before_rename_hook: H,
) -> Result<CowGgufExportSummary>
where
    C: FnMut(&File, &File, &CStr) -> std::io::Result<()>,
    H: FnMut(&Path) -> Result<()>,
{
    if model.qwen4.is_some() {
        return Err(Error::Unsupported("wsp: merged Qwen4 GGUF export is not supported".into()));
    }
    session.verify_model(model)?;

    // 1. Canonicalize `base_gguf` & resolve `out_gguf` (MAX_LINKS = 32); refuse dir / in-place.
    let base_canon = std::fs::canonicalize(base_gguf)
        .map_err(|e| Error::Io(format!("{}: {e}", base_gguf.display())))?;
    let base_md = std::fs::metadata(&base_canon)
        .map_err(|e| Error::Io(format!("{}: {e}", base_canon.display())))?;
    let src_len = base_md.len();

    let out_raw = out_gguf.to_string_lossy();
    if out_raw.ends_with('/') {
        return Err(Error::InvalidArgument(format!(
            "save_patched_gguf_cow: out_gguf ({}) is a directory, expected a file path",
            out_gguf.display()
        )));
    }
    let out_resolved = resolve_out_path(out_gguf)?;
    if let Ok(out_md) = std::fs::metadata(&out_resolved) {
        if out_md.is_dir() {
            return Err(Error::InvalidArgument(format!(
                "save_patched_gguf_cow: out_gguf ({}) is a directory, expected a file path",
                out_gguf.display()
            )));
        }
        if same_file(&base_md, &out_md) {
            return Err(Error::InvalidArgument(format!(
                "save_patched_gguf_cow: refusing in-place overwrite: out_gguf ({}) resolves to base_gguf ({})",
                out_gguf.display(), base_gguf.display()
            )));
        }
    }
    if out_resolved == base_canon {
        return Err(Error::InvalidArgument(format!(
            "save_patched_gguf_cow: refusing in-place overwrite: out_gguf ({}) resolves to base_gguf ({})",
            out_gguf.display(), base_gguf.display()
        )));
    }

    let (Some(out_parent), Some(out_fname)) = (out_resolved.parent(), out_resolved.file_name())
    else {
        return Err(Error::InvalidArgument(format!(
            "save_patched_gguf_cow: out_gguf ({}) has no file name",
            out_gguf.display()
        )));
    };
    if !out_parent.is_dir() {
        return Err(Error::Io(format!(
            "{}: parent directory does not exist",
            out_resolved.display()
        )));
    }

    // 2. Open GGUF header only; refuse multi-shard split GGUFs.
    let gguf = Gguf::open_header_only(&base_canon, Device::Cpu)?;
    if gguf.shard_count() != 1 {
        return Err(Error::Unsupported(format!(
            "save_patched_gguf_cow: multi-shard split GGUF ({} shards) is not supported (deferred)",
            gguf.shard_count()
        )));
    }
    let data_start = gguf.header().data_start;
    let arch = gguf.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    crate::nn::probes_nh::validate_nh_gguf_arch(model, arch)?;

    // 3. Deduplicate touched `TargetKey`s and validate every tensor span before writing anything.
    let touched: BTreeSet<TargetKey> = session.applied_edits().iter().map(|e| e.target).collect();
    let mut spans: Vec<PatchSpan> = Vec::with_capacity(touched.len());
    let mut patched_tensor_names: HashSet<String> = HashSet::new();

    for key in touched {
        if let TargetKey::PleTable(id) = key {
            return Err(Error::Unsupported(format!(
                "save_patched_gguf_cow: host-only PleTable({id}) cannot be exported into GGUF"
            )));
        }
        let (name, ssm_cfg) = if let Some(res) = crate::nn::probes_nh::resolve_nh_gguf_target(model, key, arch) {
            (res?, None)
        } else if let TargetKey::LinearAttnOut(l) = key {
            if let Some(g5) = &model.glm5 {
                if !matches!(g5.layers.get(l).map(|b| &b.mixer), Some(crate::glm5::model::Glm5Mixer::Kda(_))) {
                    return Err(Error::Unsupported(format!("save_patched_gguf_cow: layer {l} is not a KDA layer")));
                }
                let n = if g5.config.mla_nope {
                    if arch != "kimi-linear" {
                        return Err(Error::Unsupported(format!("save_patched_gguf_cow: expected general.architecture \"kimi-linear\", got {arch:?}")));
                    }
                    format!("blk.{l}.attn_output.weight")
                } else {
                    if !matches!(arch, "glm5next" | "glm5-next" | "glm_moe_dsa" | "glm_loop") {
                        return Err(Error::Unsupported(format!("save_patched_gguf_cow: expected GLM-5 general.architecture, got {arch:?}")));
                    }
                    let kda_n = format!("blk.{l}.kda_out.weight");
                    if gguf.info(&kda_n).is_some() { kda_n } else { format!("blk.{l}.ssm_out.weight") }
                };
                (n, None)
            } else {
                let Some(Mixer::Linear(la)) = model.layers.get(l).map(|b| &b.mixer) else {
                    return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
                };
                let (d, hk, hv, dv) = (model.config.hidden_size, la.cfg.num_k_heads, la.cfg.num_v_heads, la.cfg.v_head_dim);
                let Some(hv_dv) = hv.checked_mul(dv) else { return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into())); };
                if la.out_tiled.is_some() || d == 0 || hk == 0 || hv == 0 || dv == 0 || !hv.is_multiple_of(hk) {
                    return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
                }
                (key.gguf_tensor_name(), Some((d, hk, hv, dv, hv_dv)))
            }
        } else {
            (key.gguf_tensor_name(), None)
        };
        let (w, expert_base, rows, in_f) = resolve_target_slice(model, key)?;
        let t = gguf.info(&name).ok_or_else(|| {
            Error::Format(format!("save_patched_gguf_cow: tensor {name:?} not found in GGUF"))
        })?;
        let dt = w.dtype();
        if !dt.is_float() || t.ty.dtype() != Some(dt) {
            return Err(Error::Unsupported(format!(
                "save_patched_gguf_cow: GGUF tensor {name:?} is {}, expected float {dt:?} matching edited weight",
                t.ty.name()
            )));
        }
        let retile = if let Some((d, hk, hv, dv, hv_dv)) = ssm_cfg {
            if w.shape() != [d, hv_dv] || t.shape() != [d, hv_dv] {
                return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
            }
            let Some(arch) = gguf.get("general.architecture").and_then(|v| v.as_str()) else {
                return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
            };
            if !matches!(arch, "qwen35" | "qwen35moe") {
                return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
            }
            let g_hk = gguf.get(&format!("{arch}.ssm.group_count")).and_then(|v| v.as_u64());
            let g_hv = gguf.get(&format!("{arch}.ssm.time_step_rank")).and_then(|v| v.as_u64());
            let g_in = gguf.get(&format!("{arch}.ssm.inner_size")).and_then(|v| v.as_u64());
            if g_hk != Some(hk as u64) || g_hv != Some(hv as u64) || g_in != Some(hv_dv as u64) {
                return Err(Error::Unsupported(SSM_OUT_RETILE_ERR.into()));
            }
            (hk < hv).then_some(SsmOutRetile { rows: d, hk, hv, dv, elem_bytes: dt.size() })
        } else {
            None
        };
        if t.shape() != w.shape() {
            return Err(Error::Format(format!(
                "save_patched_gguf_cow: GGUF tensor {name:?} shape {:?} != weight shape {:?}",
                t.shape(),
                w.shape()
            )));
        }
        if !w.is_row_major() {
            return Err(Error::Unsupported(format!(
                "save_patched_gguf_cow: weight {name:?} is not row-major"
            )));
        }
        let storage = w.storage().ok_or_else(|| {
            Error::Unsupported(format!(
                "save_patched_gguf_cow: weight {name:?} is not materialized"
            ))
        })?;
        let w_total_bytes = w.size().checked_mul(dt.size()).ok_or_else(|| {
            Error::Format(format!("save_patched_gguf_cow: tensor {name:?} byte size overflow"))
        })?;
        if w_total_bytes != t.nbytes {
            return Err(Error::Format(format!(
                "save_patched_gguf_cow: tensor {name:?} byte length {w_total_bytes} != GGUF {}",
                t.nbytes
            )));
        }
        let tensor_file_start = data_start
            .checked_add(t.offset)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: tensor {name:?} offset overflow")))?;
        let tensor_file_end = tensor_file_start
            .checked_add(t.nbytes as u64)
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: tensor {name:?} end overflow")))?;
        if tensor_file_end > src_len {
            return Err(Error::Format(format!(
                "save_patched_gguf_cow: tensor {name:?} range [{tensor_file_start}..{tensor_file_end}) exceeds file length {src_len}"
            )));
        }

        let (elem_off, span_elems) = match key {
            TargetKey::MoeDown(_, _) | TargetKey::Gemma4MoeDown(_, _) => (
                expert_base,
                rows.checked_mul(in_f).ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: expert slice overflow for {name:?}")))?,
            ),
            _ => (0usize, w.size()),
        };
        let span_bytes = span_elems.checked_mul(dt.size())
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: span byte overflow for {name:?}")))?;
        let slice_byte_off = elem_off.checked_mul(dt.size())
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: slice byte offset overflow for {name:?}")))?;
        let file_off = tensor_file_start.checked_add(slice_byte_off as u64)
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: file offset overflow for {name:?}")))?;
        if file_off.checked_add(span_bytes as u64).is_none_or(|end| end > src_len) {
            return Err(Error::Format(format!(
                "save_patched_gguf_cow: patch span for {name:?} exceeds file length {src_len}"
            )));
        }
        let w_byte_off = w.offset().checked_add(elem_off).and_then(|e| e.checked_mul(dt.size()))
            .ok_or_else(|| Error::Format(format!("save_patched_gguf_cow: weight buffer offset overflow for {name:?}")))?;
        let buf_len = storage.buffer().len();
        if w_byte_off.checked_add(span_bytes).is_none_or(|end| end > buf_len) {
            return Err(Error::Format(format!(
                "save_patched_gguf_cow: weight buffer span [{w_byte_off}..+{span_bytes}) exceeds buffer len {buf_len}"
            )));
        }

        patched_tensor_names.insert(name);
        spans.push(PatchSpan { file_off, w_byte_off, span_bytes, storage, retile });
    }
    drop(gguf);

    // 4. Stage `.rxwsp-<tag8>-<rand16>-<pid>-<seq>.partial` in `out_parent`.
    let src_file =
        File::open(&base_canon).map_err(|e| Error::Io(format!("{}: {e}", base_canon.display())))?;
    let out_dir_fd = File::open(out_parent);
    let tag8 = tag8_hex(&out_fname.to_string_lossy());
    let rand16 = random_hex();
    let pid = std::process::id();

    let mut scratch = vec![0u8; CHUNK_BYTES];
    let mut staged_opt: Option<(PathBuf, StagedGuard, bool)> = None;

    for _ in 0..64 {
        let seq = PARTIAL_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = format!(".rxwsp-{tag8}-{rand16}-{pid}-{seq}.partial");
        let staged = out_parent.join(&fname);

        let cow_attempt: std::io::Result<()> = match &out_dir_fd {
            Ok(dir_fd) => {
                let c_fname = CString::new(fname.as_bytes()).map_err(|e| {
                    Error::InvalidArgument(format!("invalid partial file name {fname:?}: {e}"))
                })?;
                clone_fn(&src_file, dir_fd, &c_fname)
            }
            Err(e) if is_cow_fallback_errno(e) => Err(std::io::Error::from_raw_os_error(
                e.raw_os_error().unwrap_or(13),
            )),
            Err(e) => return Err(Error::Io(format!("{}: {e}", out_parent.display()))),
        };

        match cow_attempt {
            Ok(()) => {
                let md = std::fs::symlink_metadata(&staged)
                    .map_err(|e| Error::Io(format!("{}: {e}", staged.display())))?;
                let guard = StagedGuard::new(staged.clone(), &md);
                if !md.file_type().is_file() || md.file_type().is_symlink() {
                    return Err(Error::Io(format!(
                        "{}: cloned partial path is not a regular file",
                        staged.display()
                    )));
                }
                staged_opt = Some((staged, guard, true));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(os_err) if is_cow_fallback_errno(&os_err) => {
                eprintln!(
                    "warning: save_patched_gguf_cow: APFS CoW clone unavailable ({os_err}); falling back to 8 MiB streaming copy"
                );
                let mut f = match OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .custom_flags(O_NOFOLLOW)
                    .open(&staged)
                {
                    Ok(f) => f,
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(Error::Io(format!("{}: {e}", staged.display()))),
                };
                let md = f
                    .metadata()
                    .map_err(|e| Error::Io(format!("{}: {e}", staged.display())))?;
                let guard = StagedGuard::new(staged.clone(), &md);
                stream_copy_8mib(&base_canon, &mut f, &staged, &mut scratch)?;
                drop(f);
                staged_opt = Some((staged, guard, false));
                break;
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", staged.display()))),
        }
    }

    let (staged, mut guard, used_cow) = staged_opt.ok_or_else(|| {
        Error::Io(format!("{}: no free partial file name", out_parent.display()))
    })?;
    drop(src_file);
    drop(out_dir_fd);

    let io_staged = |e: std::io::Error| Error::Io(format!("{}: {e}", staged.display()));
    let md = std::fs::symlink_metadata(&staged).map_err(io_staged)?;
    if !md.file_type().is_file() || md.file_type().is_symlink() {
        return Err(Error::Io(format!(
            "{}: staged partial is not a regular file",
            staged.display()
        )));
    }
    let mode = md.permissions().mode();
    if mode & 0o200 == 0 {
        std::fs::set_permissions(&staged, Permissions::from_mode(mode | 0o200))
            .map_err(io_staged)?;
    }

    let file = OpenOptions::new()
        .write(true)
        .custom_flags(O_NOFOLLOW)
        .open(&staged)
        .map_err(io_staged)?;
    let fmd = file.metadata().map_err(io_staged)?;
    if fmd.len() != src_len {
        return Err(Error::Io(format!(
            "{}: cloned length {} != source length {src_len}",
            staged.display(),
            fmd.len()
        )));
    }
    if same_file(&base_md, &fmd) {
        return Err(Error::Io(format!(
            "{}: staged partial aliases base GGUF",
            staged.display()
        )));
    }
    if (fmd.dev(), fmd.ino()) != (guard.dev, guard.ino) {
        guard.disarm();
        return Err(Error::Io(format!(
            "{}: partial replaced; output unchanged",
            staged.display()
        )));
    }

    // 5. Flush any pending GPU writes, then patch ONLY touched float spans via `write_all_at`.
    if !spans.is_empty()
        && let Ok(ctx) = crate::context()
    {
        ctx.queue.command_buffer()?.commit_and_wait()?;
    }

    let mut bytes_written = 0u64;
    for sp in &spans {
        if let Some(rt) = sp.retile {
            bytes_written += write_retiled_ssm_out(&file, sp, rt, &mut scratch, io_staged)?;
            continue;
        }
        let mut rem = sp.span_bytes;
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

    // 6. Sync, verify `still_ours()`, atomic rename, and disarm guard.
    file.sync_all().map_err(io_staged)?;
    drop(file);

    before_rename_hook(&staged)?;
    if !guard.still_ours() {
        guard.disarm();
        return Err(Error::Io(format!(
            "{}: partial replaced; output unchanged",
            staged.display()
        )));
    }
    std::fs::rename(&staged, &out_resolved).map_err(|e| {
        Error::Io(format!("{} -> {}: {e}", staged.display(), out_resolved.display()))
    })?;
    guard.disarm();

    Ok(CowGgufExportSummary {
        used_cow,
        bytes_written,
        tensors_patched: patched_tensor_names.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::{SsmOutRetile, retile_ssm_out_rows};

    #[test]
    fn retile_ssm_out_rows_preserves_special_bits_and_non_involutory_2x6_order() {
        // (Hk=2, Hv=6, R=3): HF head h -> disk slot (h%3)*2 + h/3 => disk slots hold HF [0, 3, 1, 4, 2, 5].
        let expected_hf_at_disk = [0usize, 3, 1, 4, 2, 5];
        for (elem_bytes, specials) in [
            (4usize, [0x8000_0000u32, 0x0000_0001, 0x8000_0007, 0x7fc0_1234, 0xffc0_5678, 0x7f80_0001]),
            (2usize, [0x8000u32, 0x0001, 0x8005, 0x7e01, 0xfe23, 0x7fc5]),
        ] {
            let (rows, dv) = (2usize, 2usize);
            let head_bytes = dv * elem_bytes;
            let row_bytes = 6 * head_bytes;
            let mut src = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for (h, &sp) in specials.iter().enumerate() {
                    let base = r * row_bytes + h * head_bytes;
                    let w0 = sp ^ ((r as u32) << 4);
                    let w1 = (sp ^ 0x0000_00aa) ^ ((r as u32) << 4);
                    if elem_bytes == 4 {
                        src[base..base + 4].copy_from_slice(&w0.to_le_bytes());
                        src[base + 4..base + 8].copy_from_slice(&w1.to_le_bytes());
                    } else {
                        src[base..base + 2].copy_from_slice(&(w0 as u16).to_le_bytes());
                        src[base + 2..base + 4].copy_from_slice(&(w1 as u16).to_le_bytes());
                    }
                }
            }
            let mut dst = vec![0u8; src.len()];
            retile_ssm_out_rows(&src, &mut dst, rows, SsmOutRetile { rows, hk: 2, hv: 6, dv, elem_bytes });
            for r in 0..rows {
                for (disk_h, &hf_h) in expected_hf_at_disk.iter().enumerate() {
                    let s_lo = r * row_bytes + hf_h * head_bytes;
                    let d_lo = r * row_bytes + disk_h * head_bytes;
                    assert_eq!(&dst[d_lo..d_lo + head_bytes], &src[s_lo..s_lo + head_bytes]);
                }
            }
        }
    }
}
