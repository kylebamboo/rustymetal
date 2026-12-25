//! safetensors files: zero-copy loading and saving.
//!
//! Loading maps the file privately (copy-on-write) in page-aligned windows. If the data
//! section starts on an 8-byte boundary (files written with a padded header, as [`save`]
//! and the reference `safetensors` writer do), each window is one Metal buffer of at most
//! `min(maxBufferLength, 8 GiB)`, cut so a tensor that fits never straddles it, and every
//! tensor is an array over the window that contains it at a buffer-local element offset:
//! zero-copy, only the header is read and the OS pages weights in on use. Otherwise (MLX
//! writes unpadded headers, so its data section usually starts at an odd byte) the file is
//! copied once into page-aligned memory shifted so the data section is 8-byte aligned, and
//! tensors share that copy when it fits in one buffer. A tensor whose position is still not
//! a multiple of its element size, or whose buffer-local range exceeds 32-bit indexing, or
//! which no window contains whole, is copied on its own. The format is little-endian; so is every supported target (checked at
//! compile time).
//!
//! The header is validated strictly: known dtypes only, `data_offsets` within the data
//! section, sizes equal to `prod(shape) * dtype size`, no overlapping tensors, no unknown
//! fields. A tensor of a dtype rustymetal cannot compute with (e.g. I64) is listed but
//! [`SafeTensors::get`] refuses it.

#[cfg(not(target_endian = "little"))]
compile_error!("safetensors data is little-endian; big-endian targets would need byte swapping");

/// Warning printed when an opened safetensors file is not mapped (`!SafeTensors::is_mapped()`):
/// an unpadded header (MLX writes them), no window fitting the device's largest buffer, or
/// `--no-mmap`. Its tensors are copied into anonymous memory instead of viewed zero-copy.
fn not_mapped_warning(path: &Path) -> String {
    format!(
        "warning: {}: safetensors weights are not mapped (unpadded header, no window fit, or --no-mmap); copied into anonymous memory instead of viewed zero-copy",
        path.display()
    )
}

use crate::filemap::FileImage;
use crate::json::{self, Json};
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::HashMap;
use std::path::Path;

/// Largest header accepted (the format's reference implementation uses the same limit).
pub const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

/// One tensor's header entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// safetensors dtype name (`"BF16"`, `"U32"`, `"I64"`, ...).
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Byte range within the data section.
    pub begin: usize,
    pub end: usize,
}

impl TensorInfo {
    /// The rustymetal dtype, if supported.
    pub fn rustymetal_dtype(&self) -> Option<Dtype> {
        dtype_from_name(&self.dtype)
    }
}

fn dtype_from_name(name: &str) -> Option<Dtype> {
    match name {
        "F32" => Some(Dtype::F32),
        "F16" => Some(Dtype::F16),
        "BF16" => Some(Dtype::BF16),
        "U32" => Some(Dtype::U32),
        _ => None,
    }
}

pub(crate) fn dtype_name(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::U32 => "U32",
    }
}

/// Element size of every dtype the format defines.
fn format_dtype_size(name: &str) -> Option<usize> {
    Some(match name {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

/// An opened safetensors file.
pub struct SafeTensors {
    path: std::path::PathBuf,
    data_start: usize,
    image: FileImage,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
    device: Device,
}

pub(crate) fn is_host_only_ple_safetensor(name: &str) -> bool {
    name == "embed_tokens_per_layer.weight" || name.ends_with(".embed_tokens_per_layer.weight")
}

impl SafeTensors {
    /// Open `path` and parse its header. Arrays from [`SafeTensors::get`] are on `device`.
    ///
    /// The file must not be modified or truncated while it (or any array from it) is
    /// alive when it is mapped ([`SafeTensors::is_mapped`]); see `HostMem::map_file`.
    /// [`save`] replaces files atomically, so saving over an open file is safe.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<SafeTensors> {
        let max = crate::context()?.device.max_buffer_length();
        SafeTensors::open_with_buffer_limit(path, device, max)
    }

    /// [`SafeTensors::open`] as if the device's largest buffer were `max_buffer` bytes
    /// (tests the per-tensor path without a huge file).
    #[doc(hidden)]
    pub fn open_with_buffer_limit(path: impl AsRef<Path>, device: Device, max: usize) -> Result<SafeTensors> {
        let p = path.as_ref();
        let (image, (data_start, tensors, metadata)) = FileImage::open_with_barriers(p, max, false, |file, total| {
            let (data_start, tensors, metadata) = parse_header(file, total)?;
            let mut spans = Vec::with_capacity(tensors.len());
            let mut barriers = Vec::new();
            for t in &tensors {
                if is_host_only_ple_safetensor(&t.name) {
                    barriers.push((t.begin, t.end));
                } else {
                    spans.push((t.begin, t.end));
                }
            }
            Ok((data_start, (data_start, tensors, metadata), spans, barriers))
        })?;
        if !image.is_mapped() {
            eprintln!("{}", not_mapped_warning(p));
        }
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(SafeTensors { path: p.to_path_buf(), data_start, image, tensors, by_name, metadata, device })
    }

    /// `true` if tensors are views of the file mapping itself (zero-copy). `false` if the
    /// file was copied once into aligned memory (data section not 8-byte aligned, or no
    /// mapping possible), or no page-aligned window fits in the device's largest buffer.
    pub fn is_mapped(&self) -> bool {
        self.image.is_mapped()
    }

    /// Header entries in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// `__metadata__` (string to string), in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The tensor as an array over the file's shared storage when its position is aligned
    /// to its element size (and within 32-bit element indexing), otherwise a copy of its
    /// bytes.
    pub fn get(&self, name: &str) -> Result<Array> {
        let t = self.info(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        let dt = t.rustymetal_dtype().ok_or_else(|| Error::Unsupported(format!("tensor {name:?} has dtype {}", t.dtype)))?;
        self.image.array(dt, &t.shape, t.begin, t.end, self.device)
    }

    /// A copy of the tensor's bytes exactly as stored (little-endian, row-major), for any
    /// dtype.
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.info(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        self.image.bytes(t.begin, t.end)
    }

    /// Zero-copy read-only view of the tensor's raw bytes (little-endian, row-major), for any dtype.
    pub(crate) fn raw_slice(&self, name: &str) -> Result<&[u8]> {
        let t = self.info(name).ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        self.image.slice(t.begin, t.end)
    }

    /// Drop the process's resident file pages of `name`'s bytes once they have been copied (see
    /// `ReadOnlyMap::release`): the bytes stay readable, arrays viewing the file are unaffected.
    pub(crate) fn release_tensor_bytes(&self, name: &str) {
        if let Some(t) = self.info(name) {
            self.image.release(t.begin, t.end);
        }
    }

    /// Bytes released from the read-only file mapping so far via [`Self::release_tensor_bytes`].
    pub fn released_bytes(&self) -> usize {
        self.image.released_bytes()
    }

    /// Whether [`SafeTensors::get`] shares the file's storage for `name` (no per-tensor
    /// copy). Zero-copy overall if also [`SafeTensors::is_mapped`].
    pub fn is_shared(&self, name: &str) -> bool {
        self.info(name).and_then(|t| t.rustymetal_dtype().map(|dt| (t, dt))).is_some_and(|(t, dt)| self.image.is_shared(t.begin, t.end, dt.size()))
    }

    /// Backing file path, data-section-relative tensor info, and [`FileImage`] for host-only
    /// tables such as Gemma 4's `embed_tokens_per_layer.weight`.
    pub(crate) fn ple_location(&self, name: &str) -> Option<(&TensorInfo, &Path, &FileImage)> {
        let t = self.info(name)?;
        let _ = self.data_start;
        Some((t, self.path.as_path(), &self.image))
    }
}

pub(crate) type Header = (usize, Vec<TensorInfo>, Vec<(String, String)>);

/// Parse only the safetensors header of `path` using plain [`std::fs::File`] I/O (zero `mmap`,
/// zero `unsafe`). Returns `(data_start, tensors, metadata)`.
pub(crate) fn parse_header_from_file(path: &Path) -> Result<Header> {
    let mut file = crate::filemap::open_file_nonblocking(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    parse_header_from_fd(&mut file, path)
}

pub(crate) fn parse_header_from_fd(f: &mut std::fs::File, path: &Path) -> Result<Header> {
    use std::io::Read as _;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let meta = f.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Format(format!("{}: expected a regular safetensors file", path.display())));
    }
    let total = usize::try_from(meta.len())
        .map_err(|_| Error::Format(format!("{}: file length overflows usize", path.display())))?;
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Format(format!("{}: file shorter than the 8-byte header length", path.display()))
        } else {
            io(e)
        }
    })?;
    let n = usize::try_from(u64::from_le_bytes(n8))
        .map_err(|_| Error::Format(format!("{}: header length overflows", path.display())))?;
    if n > MAX_HEADER_BYTES {
        return Err(Error::Format(format!(
            "{}: header of {n} bytes exceeds {MAX_HEADER_BYTES}",
            path.display()
        )));
    }
    let data_start = 8usize
        .checked_add(n)
        .filter(|&e| e <= total)
        .ok_or_else(|| Error::Format(format!("{}: header extends past the end of the file", path.display())))?;
    let mut buf = vec![0u8; data_start];
    buf[..8].copy_from_slice(&n8);
    f.read_exact(&mut buf[8..]).map_err(io)?;
    parse_header(&buf, total).map_err(|m| Error::Format(format!("{}: {m}", path.display())))
}

/// Parse and validate the header of a file image (or prefix of length `<= total`). Returns (data
/// section start, tensors in file order, metadata).
pub(crate) fn parse_header(file: &[u8], total: usize) -> std::result::Result<Header, String> {
    let n8: [u8; 8] = file.get(..8).and_then(|b| b.try_into().ok()).ok_or("file shorter than the 8-byte header length")?;
    let n = usize::try_from(u64::from_le_bytes(n8)).map_err(|_| "header length overflows")?;
    if n > MAX_HEADER_BYTES {
        return Err(format!("header of {n} bytes exceeds {MAX_HEADER_BYTES}"));
    }
    let data_start = 8usize.checked_add(n).filter(|&e| e <= total).ok_or("header extends past the end of the file")?;
    let head = file.get(8..data_start).ok_or("header extends past prefix")?;
    if head.first() != Some(&b'{') {
        return Err("header does not start with `{`".into());
    }
    let j = json::parse_bytes(head).map_err(|e| format!("header: {e}"))?;
    let data_len = total - data_start;
    let mut tensors = vec![];
    let mut metadata = vec![];
    for (name, v) in j.as_object().ok_or("header is not an object")? {
        if name == "__metadata__" {
            for (k, mv) in v.as_object().ok_or("__metadata__ is not an object")? {
                metadata.push((k.clone(), mv.as_str().ok_or_else(|| format!("__metadata__.{k} is not a string"))?.to_string()));
            }
            continue;
        }
        tensors.push(parse_entry(name, v, data_len)?);
    }
    // no two tensors may share bytes
    let mut spans: Vec<(usize, usize, &str)> = tensors.iter().filter(|t| t.end > t.begin).map(|t| (t.begin, t.end, t.name.as_str())).collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2));
        }
    }
    Ok((data_start, tensors, metadata))
}

fn parse_entry(name: &str, v: &Json, data_len: usize) -> std::result::Result<TensorInfo, String> {
    let fields = v.as_object().ok_or_else(|| format!("{name}: entry is not an object"))?;
    if let Some((k, _)) = fields.iter().find(|(k, _)| !matches!(k.as_str(), "dtype" | "shape" | "data_offsets")) {
        return Err(format!("{name}: unknown field {k:?}"));
    }
    let dtype = v.get("dtype").and_then(Json::as_str).ok_or_else(|| format!("{name}: missing dtype"))?.to_string();
    let esize = format_dtype_size(&dtype).ok_or_else(|| format!("{name}: unknown dtype {dtype:?}"))?;
    let as_usize = |j: &Json| j.as_u64().and_then(|x| usize::try_from(x).ok());
    let shape: Vec<usize> = v
        .get("shape")
        .and_then(Json::as_array)
        .ok_or_else(|| format!("{name}: missing shape"))?
        .iter()
        .map(|d| as_usize(d).ok_or_else(|| format!("{name}: shape entries must be non-negative integers")))
        .collect::<std::result::Result<_, _>>()?;
    let offs = v.get("data_offsets").and_then(Json::as_array).ok_or_else(|| format!("{name}: missing data_offsets"))?;
    let [b, e] = offs else { return Err(format!("{name}: data_offsets must have two entries")) };
    let (begin, end) = (as_usize(b), as_usize(e));
    let (Some(begin), Some(end)) = (begin, end) else { return Err(format!("{name}: data_offsets must be non-negative integers")) };
    if begin > end || end > data_len {
        return Err(format!("{name}: data_offsets [{begin}, {end}) outside the data section of {data_len} bytes"));
    }
    let bytes = shape.iter().try_fold(esize, |a, &d| a.checked_mul(d)).ok_or_else(|| format!("{name}: size overflows"))?;
    if bytes != end - begin {
        return Err(format!("{name}: {dtype} {shape:?} is {bytes} bytes but data_offsets span {}", end - begin));
    }
    Ok(TensorInfo { name: name.to_string(), dtype, shape, begin, end })
}

/// Write `tensors` (F32, F16, BF16 or U32) and string `metadata` to `path` in safetensors
/// format: header padded with spaces to a multiple of 8 bytes, data in the given order.
pub fn save(path: impl AsRef<Path>, tensors: &[(&str, &Array)], metadata: &[(&str, &str)]) -> Result<()> {
    let path = path.as_ref();
    let mut header = vec![];
    if !metadata.is_empty() {
        let m = metadata.iter().map(|(k, v)| (k.to_string(), Json::String(v.to_string()))).collect();
        header.push(("__metadata__".to_string(), Json::Object(m)));
    }
    let mut data: Vec<u8> = vec![];
    for (name, a) in tensors {
        if *name == "__metadata__" {
            return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
        }
        let begin = data.len();
        let bits = a.to_bits()?;
        match a.dtype().size() {
            4 => bits.iter().for_each(|b| data.extend_from_slice(&b.to_le_bytes())),
            _ => bits.iter().for_each(|&b| data.extend_from_slice(&(b as u16).to_le_bytes())),
        }
        let entry = vec![
            ("dtype".to_string(), Json::String(dtype_name(a.dtype()).into())),
            ("shape".to_string(), Json::Array(a.shape().iter().map(|&d| Json::from_u64(d as u64)).collect())),
            ("data_offsets".to_string(), Json::Array(vec![Json::from_u64(begin as u64), Json::from_u64(data.len() as u64)])),
        ];
        header.push((name.to_string(), Json::Object(entry)));
    }
    let mut h = Json::Object(header).to_json().into_bytes();
    // reject duplicate names (the reader would refuse the file)
    json::parse_bytes(&h).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h.len() + data.len());
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    // write a temporary file next to the target and rename it over the target: a file
    // that is currently mapped (opened earlier) keeps its contents
    let name = path.file_name().ok_or_else(|| Error::InvalidArgument(format!("{} is not a file path", path.display())))?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".tmp-{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    std::fs::write(&tmp, out).map_err(io)?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io(e)
    })
}

/// 1 MiB streaming buffer size for unmapped safetensors rewrites.
const STREAM_BUF_BYTES: usize = 1024 * 1024;

static REWRITE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct TmpUnlinkGuard(Option<std::path::PathBuf>);
impl Drop for TmpUnlinkGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Read one tensor's raw payload bytes directly from `path` using plain [`std::fs::File`] I/O
/// (zero `mmap`, zero Metal buffer allocations, works for any safetensors dtype).
pub fn read_tensor_bytes_unmapped(path: &Path, data_start: usize, info: &TensorInfo) -> Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    read_tensor_bytes_from_fd(&mut file, path, data_start, info)
}

pub(crate) fn read_tensor_bytes_from_fd(
    f: &mut std::fs::File, path: &Path, data_start: usize, info: &TensorInfo,
) -> Result<Vec<u8>> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let len = info.end.checked_sub(info.begin).ok_or_else(|| {
        Error::Format(format!("{}: invalid data_offsets for {:?}", path.display(), info.name))
    })?;
    let file_off = data_start
        .checked_add(info.begin)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| Error::Format(format!("{}: offset overflow for {:?}", path.display(), info.name)))?;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    f.seek(SeekFrom::Start(file_off)).map_err(io)?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(io)?;
    Ok(buf)
}

/// Encode arbitrary raw-dtype tensors (`(name, dtype, shape, bytes)`) and `__metadata__` into
/// an 8-byte-header-padded safetensors byte buffer (zero GPU context required).
pub fn encode_raw_safetensors(
    tensors: &[(&str, &str, &[usize], &[u8])],
    metadata: &[(&str, &str)],
) -> Result<Vec<u8>> {
    let mut header = Vec::with_capacity(tensors.len() + usize::from(!metadata.is_empty()));
    if !metadata.is_empty() {
        let m = metadata.iter().map(|(k, v)| (k.to_string(), Json::String(v.to_string()))).collect();
        header.push(("__metadata__".to_string(), Json::Object(m)));
    }
    let mut offset = 0usize;
    for &(name, dtype, shape, bytes) in tensors {
        if name == "__metadata__" {
            return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
        }
        let esize = format_dtype_size(dtype)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown safetensors dtype {dtype:?}")))?;
        let expected = shape
            .iter()
            .try_fold(esize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidArgument(format!("{name}: shape size overflows usize")))?;
        if expected != bytes.len() {
            return Err(Error::InvalidArgument(format!(
                "{name}: {dtype} {shape:?} expects {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| Error::InvalidArgument(format!("{name}: payload offset overflows usize")))?;
        let entry = vec![
            ("dtype".to_string(), Json::String(dtype.to_string())),
            ("shape".to_string(), Json::Array(shape.iter().map(|&d| Json::from_u64(d as u64)).collect())),
            ("data_offsets".to_string(), Json::Array(vec![Json::from_u64(offset as u64), Json::from_u64(end as u64)])),
        ];
        header.push((name.to_string(), Json::Object(entry)));
        offset = end;
    }
    let mut h = Json::Object(header).to_json().into_bytes();
    json::parse_bytes(&h).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h.len() + offset);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for &(_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// Stream-rewrite safetensors file `src` to `dst`, replacing only the raw byte payloads listed in
/// `replacements` while preserving every untouched tensor, raw dtype (`F8_E4M3`, `F8_E8M0`, `U8`,
/// `BF16`, `I64`, ...), and `__metadata__` entry. Uses a `1 MiB` [`std::io::BufWriter`] and
/// atomic `AtomicU64`-suffixed temporary rename (`O_NOFOLLOW | create_new`).
pub fn rewrite_file_streaming(
    src: &Path,
    dst: &Path,
    replacements: &HashMap<String, Vec<u8>>,
) -> Result<u64> {
    use std::io::{BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
    use std::os::unix::fs::OpenOptionsExt as _;
    use std::sync::atomic::Ordering;

    let (data_start, tensors, metadata) = parse_header_from_file(src)?;
    let by_name: HashMap<&str, &TensorInfo> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    for (name, rep) in replacements {
        let info = by_name.get(name.as_str()).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "rewrite_file_streaming: replacement tensor {name:?} not found in {}",
                src.display()
            ))
        })?;
        let span = info.end - info.begin;
        if rep.len() != span {
            return Err(Error::InvalidArgument(format!(
                "rewrite_file_streaming: replacement {name:?} len {} != source span {span}",
                rep.len()
            )));
        }
    }

    let mut header = Vec::with_capacity(tensors.len() + usize::from(!metadata.is_empty()));
    if !metadata.is_empty() {
        let m = metadata.iter().map(|(k, v)| (k.clone(), Json::String(v.clone()))).collect();
        header.push(("__metadata__".to_string(), Json::Object(m)));
    }
    let mut out_offset = 0u64;
    for t in &tensors {
        let nbytes = (t.end - t.begin) as u64;
        let end = out_offset
            .checked_add(nbytes)
            .ok_or_else(|| Error::Format(format!("{}: data offset overflow at {:?}", src.display(), t.name)))?;
        let entry = vec![
            ("dtype".to_string(), Json::String(t.dtype.clone())),
            ("shape".to_string(), Json::Array(t.shape.iter().map(|&d| Json::from_u64(d as u64)).collect())),
            ("data_offsets".to_string(), Json::Array(vec![Json::from_u64(out_offset), Json::from_u64(end)])),
        ];
        header.push((t.name.clone(), Json::Object(entry)));
        out_offset = end;
    }
    let mut hbytes = Json::Object(header).to_json().into_bytes();
    json::parse_bytes(&hbytes).map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    hbytes.resize(hbytes.len().div_ceil(8) * 8, b' ');

    let dst_name = dst
        .file_name()
        .ok_or_else(|| Error::InvalidArgument(format!("{} is not a file path", dst.display())))?;
    let parent = dst.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    }

    let pid = std::process::id();
    let mut staged: Option<(std::path::PathBuf, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = REWRITE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(dst_name);
        tmp_name.push(format!(".tmp-{pid}-{seq}"));
        let tmp = dst.with_file_name(tmp_name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(kernels::metal::sys::O_NOFOLLOW)
            .open(&tmp)
        {
            Ok(f) => {
                staged = Some((tmp, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(Error::Io(format!("{}: {e}", tmp.display()))),
        }
    }
    let (tmp_path, dst_file) = staged
        .ok_or_else(|| Error::Io(format!("{}: no free temporary file name", parent.display())))?;
    let mut guard = TmpUnlinkGuard(Some(tmp_path.clone()));

    let io_src = |e: std::io::Error| Error::Io(format!("{}: {e}", src.display()));
    let io_dst = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
    let mut src_file = std::fs::File::open(src).map_err(io_src)?;
    let mut writer = BufWriter::with_capacity(STREAM_BUF_BYTES, dst_file);
    writer.write_all(&(hbytes.len() as u64).to_le_bytes()).map_err(io_dst)?;
    writer.write_all(&hbytes).map_err(io_dst)?;

    let mut chunk = vec![0u8; STREAM_BUF_BYTES];
    for t in &tensors {
        if let Some(rep) = replacements.get(&t.name) {
            writer.write_all(rep).map_err(io_dst)?;
        } else {
            let file_off = (data_start + t.begin) as u64;
            src_file.seek(SeekFrom::Start(file_off)).map_err(io_src)?;
            let mut rem = t.end - t.begin;
            while rem > 0 {
                let take = rem.min(chunk.len());
                src_file.read_exact(&mut chunk[..take]).map_err(io_src)?;
                writer.write_all(&chunk[..take]).map_err(io_dst)?;
                rem -= take;
            }
        }
    }
    writer.flush().map_err(io_dst)?;
    writer.get_ref().sync_all().map_err(io_dst)?;
    drop(writer);

    std::fs::rename(&tmp_path, dst).map_err(|e| Error::Io(format!("{}: {e}", dst.display())))?;
    guard.0 = None;
    match std::fs::File::open(parent).and_then(|f| f.sync_all()) {
        Ok(()) => {}
        Err(e)
            if matches!(
                e.raw_os_error(),
                Some(1 | 13 | 22) | Some(kernels::metal::sys::ERRNO_ENOTSUP)
            ) || matches!(
                e.kind(),
                std::io::ErrorKind::PermissionDenied
                    | std::io::ErrorKind::InvalidInput
                    | std::io::ErrorKind::Unsupported
            ) => {}
        Err(e) => return Err(Error::Io(format!("{}: {e}", parent.display()))),
    }
    Ok(8u64 + (hbytes.len() as u64) + out_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header.as_bytes());
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn not_mapped_warning_names_the_file_and_says_copied() {
        assert_eq!(
            not_mapped_warning(Path::new("/models/x.safetensors")),
            "warning: /models/x.safetensors: safetensors weights are not mapped (unpadded header, no window fit, or --no-mmap); copied into anonymous memory instead of viewed zero-copy"
        );
    }

    #[test]
    fn header_validation() {
        let ok = file(r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"I64","shape":[],"data_offsets":[8,16]}}"#, &[0; 16]);
        let (start, t, m) = parse_header(&ok, ok.len()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((start, t.len(), m), (ok.len() - 16, 2, vec![("format".to_string(), "pt".to_string())]));
        let bad = [
            (r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#, "data_offsets span 8"),
            (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#, "outside the data section of 8 bytes"),
            (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#, "outside the data section of 8 bytes"),
            (r#"{"a":{"dtype":"Q4","shape":[2],"data_offsets":[0,8]}}"#, "unknown dtype \"Q4\""),
            (r#"{"a":{"dtype":"F32","shape":[2.0],"data_offsets":[0,8]}}"#, "shape entries must be non-negative integers"),
            (r#"{"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}"#, "shape entries must be non-negative integers"),
            (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"x":1}}"#, "unknown field \"x\""),
            (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}}"#, "data_offsets must have two entries"),
            (r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}}"#, "overlap"),
            (r#"{"__metadata__":{"k":1}}"#, "__metadata__.k is not a string"),
            (r#"[]"#, "header does not start with `{`"),
            (r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#, "size overflows"),
        ];
        for (h, want_err) in bad {
            let f = file(h, &[0; 8]);
            let err = parse_header(&f, f.len()).expect_err(&format!("accepted {h}"));
            assert!(err.contains(want_err), "header {h}: got {err:?}, expected substring {want_err:?}");
        }
        let mut long = file("{}", &[]);
        long[..8].copy_from_slice(&1000u64.to_le_bytes());
        let err_long = parse_header(&long, long.len()).expect_err("header past EOF");
        assert!(err_long.contains("header extends past the end of the file"), "got {err_long:?}");
        let err_short = parse_header(&[1, 2, 3], 3).expect_err("short file");
        assert!(err_short.contains("file shorter than the 8-byte header length"), "got {err_short:?}");
        // trailing spaces (padding) in the header are fine
        let padded = file("{}      ", &[]);
        assert!(parse_header(&padded, padded.len()).is_ok());
    }
}
