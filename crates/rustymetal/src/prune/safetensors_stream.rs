//! Hardened zero-copy streaming Safetensors reader and atomic shard writer.
//!
//! Never calls [`crate::safetensors::save`] (which buffers `2x` full-shard bytes in RAM).
//! Instead:
//! - Input shards are mapped read-only via [`FileImage::open`] with `max_buffer = 0`, allocating
//!   zero Metal buffers (`peak_metal_alloc_bytes == 0`) and zero `HostMem` windows while
//!   validating headers strictly.
//! - Output shards, rewritten JSON files, and copied sidecars go through [`ReplacingFile::create`]
//!   (`create_new` + `O_NOFOLLOW` + drop-guard `.partial` cleanup), [`InterruptScope::enter`],
//!   per-tensor [`check_interrupt`], and a canonical SIGBUS input-as-output check.
//! - Tensor payloads borrow immutable `&[u8]` slices directly from [`FileImage::slice`], stream
//!   through a `1 MiB` [`BufWriter`], and immediately release resident pages via
//!   [`FileImage::release`].

use crate::filemap::FileImage;
use crate::gguf_write::{InterruptScope, ReplacingFile, check_interrupt};
use crate::hf_to_gguf::TensorHook;
use crate::json::{self, Json};
use crate::safetensors::MAX_HEADER_BYTES;
use crate::{Error, Result};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// One tensor's validated header entry in a [`StreamReader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Byte range `[begin, end)` within the shard's data section.
    pub begin: usize,
    pub end: usize,
}

impl StreamTensorInfo {
    /// Byte length `end - begin` of this tensor in the data section.
    pub fn byte_len(&self) -> usize {
        self.end - self.begin
    }
}

/// Read-only Safetensors shard reader backed by [`FileImage`] with zero Metal allocations.
pub struct StreamReader {
    path: PathBuf,
    image: FileImage,
    tensors: Vec<StreamTensorInfo>,
    by_name: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
}

impl StreamReader {
    /// Open `path`, strictly validate its Safetensors header, and prepare zero-copy host slices
    /// without initializing a Metal context or allocating GPU windows.
    pub fn open(path: impl AsRef<Path>) -> Result<StreamReader> {
        let path = path.as_ref();
        let (image, (tensors, metadata)) = FileImage::open(path, 0, false, |file, _| {
            let (data_start, tensors, metadata) = parse_header(file)?;
            let spans = tensors.iter().map(|t| (t.begin, t.end)).collect();
            Ok((data_start, (tensors, metadata), spans))
        })?;
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(StreamReader {
            path: path.to_path_buf(),
            image,
            tensors,
            by_name,
            metadata,
        })
    }

    /// Source file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Header entries in file order.
    pub fn tensors(&self) -> &[StreamTensorInfo] {
        &self.tensors
    }

    /// Look up a tensor entry by name.
    pub fn info(&self, name: &str) -> Option<&StreamTensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// `__metadata__` key-value pairs in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// Zero-copy `&[u8]` slice of data-section range `[begin, end)`.
    pub fn slice(&self, begin: usize, end: usize) -> Result<&[u8]> {
        self.image.slice(begin, end)
    }

    /// Zero-copy `&[u8]` slice of tensor `name`.
    pub fn tensor_slice(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .info(name)
            .ok_or_else(|| Error::InvalidArgument(format!("no tensor named {name:?}")))?;
        self.image.slice(t.begin, t.end)
    }

    /// Release resident read-only file pages covering data-section range `[begin, end)`.
    pub fn release(&self, begin: usize, end: usize) {
        self.image.release(begin, end);
    }

    /// Release resident read-only file pages covering tensor `name`.
    pub fn release_tensor_bytes(&self, name: &str) {
        if let Some(t) = self.info(name) {
            self.image.release(t.begin, t.end);
        }
    }

    /// Total bytes released via [`StreamReader::release`] so far.
    pub fn released_bytes(&self) -> usize {
        self.image.released_bytes()
    }
}

/// One output tensor referencing a zero-copy byte range inside a [`StreamReader`].
pub struct StreamTensorEntry<'a> {
    pub out_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub reader: &'a StreamReader,
    pub src_begin: usize,
    pub src_end: usize,
}

/// Payload source for one output tensor in [`write_safetensors_mixed_shard`].
pub enum StreamPayloadSource<'a> {
    /// One or more zero-copy `[begin, end)` spans in a [`StreamReader`] (pages released per span).
    ReaderSpans {
        reader: &'a StreamReader,
        spans: Vec<(usize, usize)>,
    },
    /// Caller-owned raw little-endian bytes (e.g. a newly solved `down_proj.weight`).
    OwnedBytes(&'a [u8]),
}

/// One output tensor referencing either zero-copy [`StreamReader`] spans or owned bytes.
pub struct StreamMixedEntry<'a> {
    pub out_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub source: StreamPayloadSource<'a>,
}

/// One output tensor assembled zero-copy from one or more `[begin, end)` spans in a [`StreamReader`].
pub struct StreamSlicedEntry<'a> {
    pub out_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub reader: &'a StreamReader,
    pub spans: Vec<(usize, usize)>,
}

/// Canonical SIGBUS guard: refuse if the resolved `target` equals any canonicalized input file.
pub fn check_not_input_file(
    target: &Path,
    canonical_inputs: &[PathBuf],
    display_output: &Path,
) -> Result<()> {
    if canonical_inputs.iter().any(|p| p == target) {
        return Err(Error::InvalidArgument(format!(
            "output {} is one of the input files",
            display_output.display()
        )));
    }
    Ok(())
}

/// Build an 8-byte space-padded Safetensors header for `entries` and `metadata`, validating that
/// all byte offsets fit and no duplicate tensor names exist.
fn build_padded_header_mixed(
    metadata: &[(String, String)],
    entries: &[StreamMixedEntry<'_>],
) -> Result<(Vec<u8>, u64)> {
    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            json::write_string(k, &mut header);
            header.push(':');
            json::write_string(v, &mut header);
        }
        header.push('}');
    }
    let mut offset = 0u64;
    for e in entries {
        if e.out_name == "__metadata__" {
            return Err(Error::InvalidArgument("tensor name __metadata__ is reserved".into()));
        }
        let span = match &e.source {
            StreamPayloadSource::ReaderSpans { spans, .. } => {
                let mut total = 0usize;
                for &(b, end_b) in spans {
                    if end_b < b {
                        return Err(Error::Internal(format!(
                            "inverted tensor range [{b}, {end_b}) for {:?}",
                            e.out_name
                        )));
                    }
                    total = total.checked_add(end_b - b).ok_or_else(|| {
                        Error::InvalidArgument(format!("tensor {:?} slice length overflows", e.out_name))
                    })?;
                }
                total
            }
            StreamPayloadSource::OwnedBytes(bytes) => bytes.len(),
        };
        let esize = format_dtype_size(&e.dtype)
            .ok_or_else(|| Error::Format(format!("{}: unknown dtype {:?}", e.out_name, e.dtype)))?;
        let expected = e
            .shape
            .iter()
            .try_fold(esize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::InvalidArgument(format!("tensor {:?} size overflows", e.out_name)))?;
        if expected != span {
            return Err(Error::InvalidArgument(format!(
                "tensor {:?}: {} {:?} needs {expected} bytes, slice has {span}",
                e.out_name, e.dtype, e.shape
            )));
        }
        let nbytes = u64::try_from(span)
            .map_err(|_| Error::InvalidArgument(format!("tensor {:?} byte length overflow", e.out_name)))?;
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| Error::InvalidArgument(format!("shard byte offset overflow at {:?}", e.out_name)))?;
        if !first {
            header.push(',');
        }
        first = false;
        json::write_string(&e.out_name, &mut header);
        header.push_str(":{\"dtype\":");
        json::write_string(&e.dtype, &mut header);
        header.push_str(",\"shape\":[");
        for (si, d) in e.shape.iter().enumerate() {
            if si > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&offset.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
        offset = end;
    }
    header.push('}');
    let mut hbytes = header.into_bytes();
    json::parse_bytes(&hbytes)
        .map_err(|e| Error::InvalidArgument(format!("tensor names: {e}")))?;
    let padded_len = hbytes
        .len()
        .div_ceil(8)
        .checked_mul(8)
        .ok_or_else(|| Error::InvalidArgument("header padding overflows".into()))?;
    if padded_len > MAX_HEADER_BYTES {
        return Err(Error::InvalidArgument(format!(
            "header of {padded_len} bytes exceeds {MAX_HEADER_BYTES}"
        )));
    }
    hbytes.resize(padded_len, b' ');
    Ok((hbytes, offset))
}

/// Stream mixed zero-copy [`StreamReader`] spans and owned byte slices atomically to `output` via
/// [`ReplacingFile`], releasing mapped file pages after each span write.
pub fn write_safetensors_mixed_shard(
    output: &Path,
    metadata: &[(String, String)],
    entries: &[StreamMixedEntry<'_>],
    canonical_inputs: &[PathBuf],
    on_tensor: Option<&TensorHook>,
    tensor_cursor: &mut usize,
) -> Result<u64> {
    let _scope = InterruptScope::enter();
    let out = ReplacingFile::create(output)?;
    check_not_input_file(out.target(), canonical_inputs, output)?;
    let (hbytes, total_data_bytes) = build_padded_header_mixed(metadata, entries)?;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", output.display()));
    out.finish(|file| {
        let mut w = BufWriter::with_capacity(1 << 20, file);
        w.write_all(&(hbytes.len() as u64).to_le_bytes()).map_err(io)?;
        w.write_all(&hbytes).map_err(io)?;
        for e in entries {
            check_interrupt()?;
            if let Some(hook) = on_tensor {
                (hook.0)(*tensor_cursor);
                check_interrupt()?;
            }
            *tensor_cursor += 1;
            match &e.source {
                StreamPayloadSource::ReaderSpans { reader, spans } => {
                    for &(b, end_b) in spans {
                        let raw = reader.slice(b, end_b)?;
                        w.write_all(raw).map_err(io)?;
                        reader.release(b, end_b);
                    }
                }
                StreamPayloadSource::OwnedBytes(bytes) => {
                    w.write_all(bytes).map_err(io)?;
                }
            }
        }
        w.flush().map_err(io)?;
        Ok(())
    })?;
    Ok(total_data_bytes)
}

/// Stream multi-span `entries` atomically to `output` via [`ReplacingFile`], borrowing raw byte
/// slices zero-copy from their [`StreamReader`]s and releasing mapped file pages per span.
pub fn write_safetensors_sliced_shard(
    output: &Path,
    metadata: &[(String, String)],
    entries: &[StreamSlicedEntry<'_>],
    canonical_inputs: &[PathBuf],
    on_tensor: Option<&TensorHook>,
    tensor_cursor: &mut usize,
) -> Result<u64> {
    let mixed: Vec<StreamMixedEntry<'_>> = entries
        .iter()
        .map(|e| StreamMixedEntry {
            out_name: e.out_name.clone(),
            dtype: e.dtype.clone(),
            shape: e.shape.clone(),
            source: StreamPayloadSource::ReaderSpans {
                reader: e.reader,
                spans: e.spans.clone(),
            },
        })
        .collect();
    write_safetensors_mixed_shard(
        output,
        metadata,
        &mixed,
        canonical_inputs,
        on_tensor,
        tensor_cursor,
    )
}

/// Stream `entries` atomically to `output` via [`ReplacingFile`], borrowing raw tensor slices
/// zero-copy from their [`StreamReader`]s and releasing mapped file pages after each tensor write.
pub fn write_safetensors_shard(
    output: &Path,
    metadata: &[(String, String)],
    entries: &[StreamTensorEntry<'_>],
    canonical_inputs: &[PathBuf],
    on_tensor: Option<&TensorHook>,
    tensor_cursor: &mut usize,
) -> Result<u64> {
    let sliced: Vec<StreamSlicedEntry<'_>> = entries
        .iter()
        .map(|e| StreamSlicedEntry {
            out_name: e.out_name.clone(),
            dtype: e.dtype.clone(),
            shape: e.shape.clone(),
            reader: e.reader,
            spans: vec![(e.src_begin, e.src_end)],
        })
        .collect();
    write_safetensors_sliced_shard(
        output,
        metadata,
        &sliced,
        canonical_inputs,
        on_tensor,
        tensor_cursor,
    )
}

/// Atomically write `bytes` to `output` via [`ReplacingFile`] after checking interrupts and the
/// canonical SIGBUS input-as-output guard.
pub fn write_atomic_bytes(
    output: &Path,
    bytes: &[u8],
    canonical_inputs: &[PathBuf],
) -> Result<()> {
    let _scope = InterruptScope::enter();
    check_interrupt()?;
    let out = ReplacingFile::create(output)?;
    check_not_input_file(out.target(), canonical_inputs, output)?;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", output.display()));
    out.finish(|mut file| {
        file.write_all(bytes).map_err(io)?;
        file.flush().map_err(io)
    })
}

/// Atomically stream-copy regular file `src` to `output` via [`ReplacingFile`].
pub fn copy_atomic_file(
    src: &Path,
    output: &Path,
    canonical_inputs: &[PathBuf],
) -> Result<()> {
    let _scope = InterruptScope::enter();
    check_interrupt()?;
    let out = ReplacingFile::create(output)?;
    check_not_input_file(out.target(), canonical_inputs, output)?;
    let mut reader =
        std::fs::File::open(src).map_err(|e| Error::Io(format!("{}: {e}", src.display())))?;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", output.display()));
    out.finish(|mut file| {
        std::io::copy(&mut reader, &mut file).map_err(io)?;
        file.flush().map_err(io)
    })
}

fn format_dtype_size(name: &str) -> Option<usize> {
    Some(match name {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}

type ParsedHeader = (usize, Vec<StreamTensorInfo>, Vec<(String, String)>);

fn parse_header(file: &[u8]) -> std::result::Result<ParsedHeader, String> {
    let n8: [u8; 8] = file
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or("file shorter than the 8-byte header length")?;
    let n = usize::try_from(u64::from_le_bytes(n8)).map_err(|_| "header length overflows")?;
    if n > MAX_HEADER_BYTES {
        return Err(format!("header of {n} bytes exceeds {MAX_HEADER_BYTES}"));
    }
    let data_start = 8usize
        .checked_add(n)
        .filter(|&e| e <= file.len())
        .ok_or("header extends past the end of the file")?;
    let head = &file[8..data_start];
    if head.first() != Some(&b'{') {
        return Err("header does not start with `{`".into());
    }
    let j = json::parse_bytes(head).map_err(|e| format!("header: {e}"))?;
    let data_len = file.len() - data_start;
    let mut tensors = Vec::new();
    let mut metadata = Vec::new();
    for (name, v) in j.as_object().ok_or("header is not an object")? {
        if name == "__metadata__" {
            for (k, mv) in v.as_object().ok_or("__metadata__ is not an object")? {
                let s = mv
                    .as_str()
                    .ok_or_else(|| format!("__metadata__.{k} is not a string"))?;
                metadata.push((k.clone(), s.to_string()));
            }
            continue;
        }
        tensors.push(parse_entry(name, v, data_len)?);
    }
    let mut spans: Vec<(usize, usize, &str)> = tensors
        .iter()
        .filter(|t| t.end > t.begin)
        .map(|t| (t.begin, t.end, t.name.as_str()))
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2));
        }
    }
    Ok((data_start, tensors, metadata))
}

fn parse_entry(name: &str, v: &Json, data_len: usize) -> std::result::Result<StreamTensorInfo, String> {
    let fields = v.as_object().ok_or_else(|| format!("{name}: entry is not an object"))?;
    if let Some((k, _)) = fields
        .iter()
        .find(|(k, _)| !matches!(k.as_str(), "dtype" | "shape" | "data_offsets"))
    {
        return Err(format!("{name}: unknown field {k:?}"));
    }
    let dtype = v
        .get("dtype")
        .and_then(Json::as_str)
        .ok_or_else(|| format!("{name}: missing dtype"))?
        .to_string();
    let esize = format_dtype_size(&dtype).ok_or_else(|| format!("{name}: unknown dtype {dtype:?}"))?;
    let as_usize = |j: &Json| j.as_u64().and_then(|x| usize::try_from(x).ok());
    let shape: Vec<usize> = v
        .get("shape")
        .and_then(Json::as_array)
        .ok_or_else(|| format!("{name}: missing shape"))?
        .iter()
        .map(|d| as_usize(d).ok_or_else(|| format!("{name}: shape entries must be non-negative integers")))
        .collect::<std::result::Result<_, _>>()?;
    let offs = v
        .get("data_offsets")
        .and_then(Json::as_array)
        .ok_or_else(|| format!("{name}: missing data_offsets"))?;
    let [b, e] = offs else {
        return Err(format!("{name}: data_offsets must have two entries"));
    };
    let (Some(begin), Some(end)) = (as_usize(b), as_usize(e)) else {
        return Err(format!("{name}: data_offsets must be non-negative integers"));
    };
    if begin > end || end > data_len {
        return Err(format!(
            "{name}: data_offsets [{begin}, {end}) outside the data section of {data_len} bytes"
        ));
    }
    let bytes = shape
        .iter()
        .try_fold(esize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| format!("{name}: size overflows"))?;
    if bytes != end - begin {
        return Err(format!(
            "{name}: {dtype} {shape:?} is {bytes} bytes but data_offsets span {}",
            end - begin
        ));
    }
    Ok(StreamTensorInfo { name: name.to_string(), dtype, shape, begin, end })
}
