//! Byte-exact (de)serialisation of a [`KvCache`]'s state for `rustymetal serve` slot save/restore
//! (`POST /slots/{id}?action=save|restore`) and the persistent `--cache-disk` prompt cache.
//!
//! The state is written as a stream of little-endian fields through a [`StateWriter`] that keeps
//! a running 64-bit checksum (appended by [`StateWriter::finish`] and verified by
//! [`StateReader::finish`]). Arrays are stored with their dtype, full shape and raw stored bits;
//! positional stores (attention K/V, MLA latents) are trimmed on disk to the cached length along
//! their row axis and padded back with zeros to their original capacity on load, so a restored
//! cache is a bit-identical replica of the saved one for every row attention can read.

use super::{KvCache, KvPlane};
use crate::alloc::Storage;
use crate::array::Array;
use crate::{Device, Dtype, Error, Result};
use std::io::{Read, Write};
use std::sync::Arc;

/// Default maximum single array payload accepted on read (4 GiB; rejects 64 GiB bombs pre-alloc).
pub(crate) const DEFAULT_MAX_ARRAY_BYTES: u64 = 4 << 30;
/// Largest token / u32 list accepted on read.
const MAX_U32S: u64 = 1 << 28;
const NO_TRIM: u8 = u8::MAX;
const SWA_RING_PLANE: u8 = 2;

/// Streaming 64-bit checksum (word-wise multiply-rotate mix; chunking-independent).
#[derive(Clone)]
pub(crate) struct StateHash {
    h: u64,
    tail: [u8; 8],
    nt: usize,
    total: u64,
}

impl StateHash {
    pub(crate) fn new() -> Self {
        StateHash { h: 0x9e37_79b9_7f4a_7c15, tail: [0; 8], nt: 0, total: 0 }
    }

    fn mix(&mut self, w: u64) {
        self.h = (self.h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29) ^ 0xff51_afd7_ed55_8ccd;
    }

    pub(crate) fn update(&mut self, mut b: &[u8]) {
        self.total = self.total.wrapping_add(b.len() as u64);
        while self.nt > 0 && !b.is_empty() {
            self.tail[self.nt] = b[0];
            self.nt += 1;
            b = &b[1..];
            if self.nt == 8 {
                self.mix(u64::from_le_bytes(self.tail));
                self.nt = 0;
            }
        }
        let (words, rest) = b.as_chunks::<8>();
        for w in words {
            self.mix(u64::from_le_bytes(*w));
        }
        for &x in rest {
            self.tail[self.nt] = x;
            self.nt += 1;
        }
    }

    pub(crate) fn digest(&self) -> u64 {
        let mut c = self.clone();
        let mut w = [0u8; 8];
        w[..c.nt].copy_from_slice(&c.tail[..c.nt]);
        c.mix(u64::from_le_bytes(w));
        c.mix(c.total);
        c.h
    }
}

fn io_err(what: &str, e: std::io::Error) -> Error {
    Error::Io(format!("{what}: {e}"))
}

fn dtype_code(dt: Dtype) -> u8 {
    match dt {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        Dtype::BF16 => 2,
        Dtype::U32 => 3,
    }
}

fn dtype_of(code: u8) -> Result<Dtype> {
    match code {
        0 => Ok(Dtype::F32),
        1 => Ok(Dtype::F16),
        2 => Ok(Dtype::BF16),
        3 => Ok(Dtype::U32),
        c => Err(Error::Format(format!("KV state: unknown dtype code {c}"))),
    }
}

/// Checksummed little-endian field writer.
pub(crate) struct StateWriter<W: Write> {
    w: W,
    hash: StateHash,
    written: u64,
}

impl<W: Write> StateWriter<W> {
    pub(crate) fn new(w: W) -> Self {
        StateWriter { w, hash: StateHash::new(), written: 0 }
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b).map_err(|e| io_err("write KV state", e))?;
        self.hash.update(b);
        self.written += b.len() as u64;
        Ok(())
    }

    pub(crate) fn u8(&mut self, v: u8) -> Result<()> {
        self.bytes(&[v])
    }

    pub(crate) fn u32(&mut self, v: u32) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn u64(&mut self, v: u64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    pub(crate) fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(v as u64)
    }

    pub(crate) fn str(&mut self, s: &str) -> Result<()> {
        self.usize(s.len())?;
        self.bytes(s.as_bytes())
    }

    pub(crate) fn u32s(&mut self, v: &[u32]) -> Result<()> {
        self.usize(v.len())?;
        let mut buf = Vec::with_capacity(v.len() * 4);
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        self.bytes(&buf)
    }

    /// One optional array: its dtype, full shape and stored bits; with `trim = Some((axis, n))`
    /// only rows `0..n` along `axis` are written (the rest reads back as zeros).
    pub(crate) fn array(&mut self, a: Option<&Array>, trim: Option<(usize, usize)>) -> Result<()> {
        self.array_without_rows(a, trim, &[])
    }

    fn array_without_rows(&mut self, a: Option<&Array>, trim: Option<(usize, usize)>, excluded: &[(usize, usize)]) -> Result<()> {
        let Some(a) = a else { return self.u8(0) };
        self.u8(1)?;
        self.u8(dtype_code(a.dtype()))?;
        let shape = a.shape().to_vec();
        self.u8(u8::try_from(shape.len()).map_err(|_| Error::Unsupported("KV state: array rank > 255".into()))?)?;
        for &d in &shape {
            self.usize(d)?;
        }
        let trim = trim.filter(|&(axis, n)| axis < shape.len() && n < shape[axis]);
        let part = match trim {
            Some((axis, n)) => {
                self.u8(u8::try_from(axis).map_err(|_| Error::Internal("trim axis".into()))?)?;
                self.usize(n)?;
                let ax = isize::try_from(axis).map_err(|_| Error::Internal("trim axis".into()))?;
                a.try_slice(ax, 0, n)?
            }
            None => {
                self.u8(NO_TRIM)?;
                self.usize(0)?;
                a.clone()
            }
        };
        let es = part.dtype().size();
        let nbytes = part.size() * es;
        self.usize(nbytes)?;
        if nbytes == 0 {
            return Ok(());
        }
        let c = part.try_contiguous()?;
        crate::eval(&[&c])?;
        let st = c.storage().ok_or_else(|| Error::Internal("KV state: evaluated array without storage".into()))?;
        let mut raw = st.buffer().to_vec::<u8>(c.offset() * es, nbytes)?;
        if !excluded.is_empty() {
            super::tq4::persist::scrub_ring_rows(&mut raw, part.shape()[2], part.shape()[3] * es, excluded);
        }
        self.bytes(&raw)
    }

    /// Append the checksum and flush; returns the inner writer and the total bytes written.
    pub(crate) fn finish(mut self) -> Result<(W, u64)> {
        let d = self.hash.digest();
        self.w.write_all(&d.to_le_bytes()).map_err(|e| io_err("write KV state", e))?;
        self.w.flush().map_err(|e| io_err("flush KV state", e))?;
        Ok((self.w, self.written + 8))
    }
}

/// Checksummed reader of a [`StateWriter`] stream.
pub(crate) struct StateReader<R: Read> {
    r: R,
    hash: StateHash,
    read: u64,
    max_array_bytes: u64,
}

impl<R: Read> StateReader<R> {
    pub(crate) fn new(r: R) -> Self {
        StateReader { r, hash: StateHash::new(), read: 0, max_array_bytes: DEFAULT_MAX_ARRAY_BYTES }
    }

    pub(crate) fn set_max_array_bytes(&mut self, cap: u64) {
        self.max_array_bytes = cap;
    }

    pub(crate) fn fill(&mut self, buf: &mut [u8]) -> Result<()> {
        self.r.read_exact(buf).map_err(|e| io_err("read KV state (truncated file?)", e))?;
        self.hash.update(buf);
        self.read += buf.len() as u64;
        Ok(())
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.fill(&mut b)?;
        Ok(b[0])
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.fill(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.fill(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub(crate) fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Format("KV state: length beyond usize".into()))
    }

    pub(crate) fn str(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_U32S {
            return Err(Error::Format(format!("KV state: string of {n} bytes")));
        }
        let mut b = vec![0u8; usize::try_from(n).map_err(|_| Error::Format("KV state: length".into()))?];
        self.fill(&mut b)?;
        String::from_utf8(b).map_err(|_| Error::Format("KV state: string is not UTF-8".into()))
    }

    pub(crate) fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.u64()?;
        if n > MAX_U32S {
            return Err(Error::Format(format!("KV state: list of {n} u32 values")));
        }
        let n = usize::try_from(n).map_err(|_| Error::Format("KV state: length".into()))?;
        let mut b = vec![0u8; n * 4];
        self.fill(&mut b)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    /// An optional array written by [`StateWriter::array`], on `device`.
    pub(crate) fn array(&mut self, device: Device) -> Result<Option<Array>> {
        self.kv_array(device, None)
    }

    /// An optional array with optional strict K/V axis-2 trim validation (`expected_trim_len`) and
    /// bounded pre-allocation cap check (`max_array_bytes`).
    pub(crate) fn kv_array(&mut self, device: Device, expected_trim_len: Option<usize>) -> Result<Option<Array>> {
        self.read_array(device, expected_trim_len, false)
    }

    pub(crate) fn sealed_array(&mut self, device: Device, rows: usize) -> Result<Option<Array>> {
        self.read_array(device, Some(rows), true)
    }

    fn read_array(&mut self, device: Device, expected_trim_len: Option<usize>, strict: bool) -> Result<Option<Array>> {
        match self.u8()? {
            0 => return Ok(None),
            1 => {}
            other => return Err(Error::Format(format!("KV state: invalid array presence flag {other}"))),
        }
        let dt = dtype_of(self.u8()?)?;
        let ndim = usize::from(self.u8()?);
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(self.usize()?);
        }
        let (axis, kept) = (self.u8()?, self.usize()?);
        let nbytes = self.u64()?;
        let es = dt.size();
        let full_elems = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| Error::Format("KV state: shape overflow".into()))?;
        let full_bytes = full_elems.checked_mul(es).ok_or_else(|| Error::Format("KV state: shape overflow".into()))?;
        if (full_bytes as u64) > self.max_array_bytes {
            return Err(Error::Format(format!(
                "KV state: array of {full_bytes} bytes exceeds cap {}",
                self.max_array_bytes
            )));
        }
        crate::layout::validate_shape(&shape)?;
        if let Some(len) = expected_trim_len {
            let valid_trim = if axis == NO_TRIM {
                kept == 0 && (!strict || (ndim == 4 && shape[2] == len))
            } else {
                axis == 2 && kept == len && ndim == 4 && kept <= shape[2]
            };
            if !valid_trim {
                return Err(Error::Format(format!(
                    "KV state: invalid K/V trim axis={axis} kept={kept} for len={len}"
                )));
            }
        }
        if axis == NO_TRIM {
            if nbytes != full_bytes as u64 {
                return Err(Error::Format(format!("KV state: payload {nbytes} != {full_bytes} bytes of {shape:?}")));
            }
            let mut host = vec![0u8; full_bytes];
            self.fill(&mut host)?;
            let mut s = Storage::alloc(full_bytes.max(es))?;
            s.write(0, &host)?;
            return Ok(Some(Array::from_storage(Arc::new(s), dt, &shape, 0, device)?));
        }
        let axis_idx = usize::from(axis);
        if axis_idx >= ndim || kept > shape[axis_idx] {
            return Err(Error::Format(format!("KV state: trim {axis_idx}:{kept} outside {shape:?}")));
        }
        let outer = shape[..axis_idx]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::Format("KV state: trim outer overflow".into()))?;
        let inner = shape[axis_idx + 1..]
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|v| v.checked_mul(es))
            .ok_or_else(|| Error::Format("KV state: trim inner overflow".into()))?;
        let saved_row = kept.checked_mul(inner).ok_or_else(|| Error::Format("KV state: trim saved_row overflow".into()))?;
        let full_row = shape[axis_idx].checked_mul(inner).ok_or_else(|| Error::Format("KV state: trim full_row overflow".into()))?;
        let expected_nbytes = outer.checked_mul(saved_row).ok_or_else(|| Error::Format("KV state: trim payload overflow".into()))?;
        if nbytes != expected_nbytes as u64 {
            return Err(Error::Format(format!("KV state: trimmed payload {nbytes} bytes does not match {shape:?} @ {kept}")));
        }
        let mut host = vec![0u8; full_bytes];
        if saved_row > 0 {
            for o in 0..outer {
                let base = o * full_row;
                self.fill(&mut host[base..base + saved_row])?;
            }
        }
        let mut s = Storage::alloc(full_bytes.max(es))?;
        s.write(0, &host)?;
        Ok(Some(Array::from_storage(Arc::new(s), dt, &shape, 0, device)?))
    }

    /// Read and verify the trailing checksum and reject any trailing bytes past EOF.
    pub(crate) fn finish(mut self) -> Result<u64> {
        let want = self.hash.digest();
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b).map_err(|e| io_err("read KV state checksum (truncated file?)", e))?;
        if u64::from_le_bytes(b) != want {
            return Err(Error::Format("KV state checksum mismatch: the file is corrupt".into()));
        }
        let mut extra = [0u8; 1];
        match self.r.read(&mut extra) {
            Ok(0) => Ok(self.read + 8),
            Ok(_) => Err(Error::Format("KV state: trailing bytes past checksum".into())),
            Err(e) => Err(io_err("check trailing bytes in KV state", e)),
        }
    }
}

type OptArrays = Vec<Option<Array>>;

fn write_opts<W: Write>(w: &mut StateWriter<W>, v: &[Option<Array>], trim: Option<(usize, usize)>) -> Result<()> {
    w.usize(v.len())?;
    for a in v {
        w.array(a.as_ref(), trim)?;
    }
    Ok(())
}

fn read_opts<R: Read>(r: &mut StateReader<R>, n: usize, device: Device, what: &str) -> Result<OptArrays> {
    let got = r.usize()?;
    if got != n {
        return Err(Error::InvalidArgument(format!("KV state: {got} {what} entries, this model's cache has {n}")));
    }
    (0..n).map(|_| r.array(device)).collect()
}

impl KvCache {
    /// Serialise full-history cache stores and persistent recurrent state at the current length.
    pub(crate) fn write_state<W: Write>(&self, w: &mut StateWriter<W>) -> Result<()> {
        if self.deepseek41.is_some() { return Err(Error::Unsupported(super::deepseek41::PERSIST_ERROR.into())); }
        if self.poisoned { return Err(Error::Unsupported("cannot save a poisoned KV cache".into())); }
        if self.config.window.is_some() { return Err(Error::Unsupported("saving a sliding-window (--kv-window) KV cache is not supported".into())); }
        if self.has_mm_positions() { return Err(Error::Unsupported("saving a KV cache that holds image tokens is not supported".into())); }
        if self.has_media_rows() { return Err(Error::Unsupported("saving a KV cache that holds image or audio tokens is not supported".into())); }
        crate::eval(&self.arrays())?;
        let len = self.len;
        let n = self.layers.len();
        w.usize(len)?;
        w.usize(n)?;
        let pos = Some((2usize, len));
        if self.config.quant.is_some_and(|q| q.is_tq4()) {
            super::tq4::persist::write_layers_v2(w, &self.layers, len)?;
        } else if self.shared_trunk.is_some() {
            for (i, l) in self.layers.iter().enumerate() {
                let (tk, tv) = match l {
                    Some((KvPlane::Single(k), KvPlane::Single(v))) => (Some(k), Some(v)),
                    None => (None, None),
                    Some(_) => return Err(Error::Internal("legacy v1 write_state encountered TQ4 plane".into())),
                };
                match self.materialize_layer_kv(i, tk, tv, len)? {
                    Some((k, v)) => {
                        crate::eval(&[&k, &v])?;
                        w.u8(1)?;
                        w.array(Some(&k), pos)?;
                        w.array(Some(&v), pos)?;
                    }
                    None => w.u8(0)?,
                }
            }
        } else {
            for (i, l) in self.layers.iter().enumerate() {
                match (len, l) {
                    (1.., Some((KvPlane::Single(k), KvPlane::Single(v)))) => {
                        let limit = self.layer_max_rows(i);
                        let end = self.ring_end();
                        w.u8(if limit == usize::MAX { 1 } else { SWA_RING_PLANE })?;
                        if limit != usize::MAX {
                            w.usize(limit)?;
                            w.usize(end)?;
                        }
                        let excluded = if self.config.state_version() == 3 && limit != usize::MAX && end > limit {
                            super::row_runs(self.slot_layout(i), len, end)
                        } else { Vec::new() };
                        for a in [k, v] {
                            w.array_without_rows(Some(a), Some((2, len.min(limit))), &excluded)?;
                        }
                    }
                    (1.., Some((KvPlane::Sealed(k), KvPlane::Sealed(v)))) => super::tq4::persist::write_sealed(w, k, v, len)?,
                    (1.., Some(_)) => {
                        return Err(Error::Internal("legacy v1 write_state encountered TQ4 plane".into()));
                    }
                    _ => w.u8(0)?,
                }
            }
        }
        for st in &self.linear {
            match st {
                Some(s) => {
                    w.u8(1)?;
                    w.array(Some(&s.conv), None)?;
                    w.array(Some(&s.s), None)?;
                }
                None => w.u8(0)?,
            }
        }
        let live = |v: &OptArrays| -> OptArrays { if len == 0 { vec![None; v.len()] } else { v.clone() } };
        write_opts(w, &live(&self.qwen4_idx_k), None)?;
        write_opts(w, &live(&self.qwen4_idx_pool), None)?;
        write_opts(w, &self.qwen4_ple_conv, None)?;
        w.u32s(&self.qwen4_prev_tokens)?;
        write_opts(w, &self.inkling2_conv, None)?;
        write_opts(w, &live(&self.mla_kv), pos)
    }

    /// Replace this (fresh, same-model) cache's state with one written by [`KvCache::write_state`].
    #[allow(dead_code)]
    pub(crate) fn read_state<R: Read>(&mut self, r: &mut StateReader<R>, device: Device) -> Result<()> {
        let ver = self.config.state_version();
        self.read_state_versioned(ver, r, device, None)
    }

    /// Version-aware state hydration (`v1` legacy single-plane or `v2` tagged single/TQ4 planes).
    pub(crate) fn read_state_versioned<R: Read>(
        &mut self,
        version: u32,
        r: &mut StateReader<R>,
        device: Device,
        expected_dims: Option<(usize, usize)>,
    ) -> Result<()> {
        self.read_state_versioned_with_legacy(version, r, device, expected_dims, None, None).map(|_| ())
    }

    /// Hydrate versioned state. Return `Ok(true)` when v2 matches only the optional legacy TQ4
    /// boundary and mask on every layer. The caller then verifies the stream and rebuilds from
    /// tokens without retaining legacy buffers.
    pub(crate) fn read_state_versioned_with_legacy<R: Read>(
        &mut self,
        version: u32,
        r: &mut StateReader<R>,
        device: Device,
        expected_dims: Option<(usize, usize)>,
        legacy_tq4: Option<((usize, usize), &[bool])>,
        sealed_slots: Option<&[Option<super::tq4::persist::SlotGeometry>]>,
    ) -> Result<bool> {
        if self.deepseek41.is_some() { return Err(Error::Unsupported(super::deepseek41::PERSIST_ERROR.into())); }
        let len = r.usize()?;
        let n = r.usize()?;
        if n != self.layers.len() {
            return Err(Error::InvalidArgument(format!("KV state has {n} layers, this model's cache has {}", self.layers.len())));
        }
        if self.config.quant.is_some_and(|q| q.is_tq4()) && version != 2 {
            return Err(Error::Format(format!(
                "KV state file version {version} cannot hydrate TQ4 KV cache (expected version 2)"
            )));
        }
        if version != self.config.state_version() && (version == 3 || self.config.state_version() == 3) {
            return Err(Error::Format("KV state file version does not match sealed KV mode".into()));
        }
        let mut ring_highwater = len;
        let (layers, legacy_boundary_matched) = if version == 2 {
            super::tq4::persist::read_layers_v2(self, r, n, len, device, expected_dims, legacy_tq4)?
        } else {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let tag = r.u8()?;
                let quant = self.effective_layer_quant(i);
                if version == 3 && quant.is_some_and(super::KvQuant::is_sealed) && tag != 0 && tag != super::tq4::persist::TAG_SEALED {
                    return Err(Error::Format("KV state: sealed layer has a non-sealed plane".into()));
                }
                match tag {
                    super::tq4::persist::TAG_SEALED if version == 3 =>
                        v.push(Some(super::tq4::persist::read_sealed(r, device, quant, len, self.config.dyadic_sparse.is_some())?)),
                    0 if len > 0 && self.slot_layout(i).ring > 0 => {
                        return Err(Error::Format("KV state: missing SWA ring plane".into()));
                    }
                    0 => v.push(None),
                    tag @ (1 | SWA_RING_PLANE) => {
                        let limit = self.layer_max_rows(i);
                        let rows = if tag == SWA_RING_PLANE {
                            let saved_ring = r.usize()?;
                            let end = r.usize()?;
                            let window = self.slot_layout(i).window as usize;
                            if limit == usize::MAX || saved_ring != limit || end < len
                                || end.saturating_sub(limit) > len.saturating_add(1).saturating_sub(window)
                            {
                                return Err(Error::Format("KV state: incompatible SWA ring geometry or cursor".into()));
                            }
                            ring_highwater = ring_highwater.max(end);
                            len.min(limit)
                        } else {
                            len
                        };
                        let trim = (rows > 0).then_some(rows);
                        let read = |r: &mut StateReader<R>, what: &str| -> Result<Array> {
                            let a = r.kv_array(device, trim)?.ok_or_else(|| Error::Format(format!("KV state: missing {what}")))?;
                            if a.ndim() != 4 || a.shape()[2] < rows {
                                return Err(Error::Format("KV state: K/V store shorter than its length".into()));
                            }
                            if tag == SWA_RING_PLANE && a.shape()[2] > limit {
                                return Err(Error::Format("KV state: SWA store has excess physical rows".into()));
                            }
                            if tag == 1 && a.shape()[2] > limit {
                                if len <= limit {
                                    return a.try_slice(2, 0, len.min(limit))?.try_copy();
                                }
                                let cut = len % limit;
                                let low = a.try_slice(2, len - cut, len)?;
                                let high = a.try_slice(2, len - limit, len - cut)?;
                                return if cut == 0 { high.try_copy() } else { Array::try_concatenate(&[&low, &high], 2) };
                            }
                            Ok(a)
                        };
                        let k = read(r, "K")?;
                        let val = read(r, "V")?;
                        v.push(Some((KvPlane::Single(k), KvPlane::Single(val))));
                    }
                    tag => return Err(Error::Format(format!("KV state: unknown plane tag {tag} at layer {i}"))),
                }
            }
            if let Some(slots) = sealed_slots {
                super::tq4::persist::validate_slots(&v, slots, len)?;
            }
            (v, false)
        };
        let mut linear = Vec::with_capacity(if legacy_boundary_matched { 0 } else { n });
        for i in 0..n {
            match r.u8()? {
                0 => {
                    if !legacy_boundary_matched {
                        linear.push(None);
                    }
                }
                1 => {
                    let conv = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing conv".into()))?;
                    let s = r.array(device)?.ok_or_else(|| Error::Format("KV state: missing state".into()))?;
                    if !legacy_boundary_matched {
                        linear.push(Some(crate::linear::LinearState { conv, s }));
                    }
                }
                tag => return Err(Error::Format(format!("KV state: unknown plane tag {tag} at layer {i}"))),
            }
        }
        let idx_k = read_opts(r, n, device, "indexer")?;
        let idx_pool = read_opts(r, n, device, "indexer pool")?;
        let ple = read_opts(r, n, device, "PLE conv")?;
        let prev = r.u32s()?;
        let ink = read_opts(r, n, device, "shortconv")?;
        let mla = read_opts(r, n, device, "MLA")?;
        self.clear_shared_trunk();
        if legacy_boundary_matched {
            drop((idx_k, idx_pool, ple, prev, ink, mla));
            self.layers = vec![None; n];
            self.linear = vec![None; n];
            self.qwen4_idx_k = vec![None; n];
            self.qwen4_idx_pool = vec![None; n];
            self.qwen4_ple_conv = vec![None; n];
            self.qwen4_prev_tokens = Vec::new();
            self.inkling2_conv = vec![None; n];
            self.mla_kv = vec![None; n];
        } else {
            self.layers = layers;
            self.linear = linear;
            self.qwen4_idx_k = idx_k;
            self.qwen4_idx_pool = idx_pool;
            self.qwen4_ple_conv = ple;
            self.qwen4_prev_tokens = prev;
            self.inkling2_conv = ink;
            self.mla_kv = mla;
        }
        self.qwen4_last_res_hc = None;
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.poisoned = false;
        self.len = len;
        self.ring_highwater = if self.has_swa_rings() { ring_highwater } else { 0 };
        self.mm_pos = Default::default();
        self.first_media_pos = None;
        self.invalidate_dyadic();
        Ok(legacy_boundary_matched)
    }

    /// Deep-copy all evaluated stores and states into independent single-owner buffers so fault-sweep
    /// tests can prefill a long prefix once and still test in-place buffer donation (`donatable(2, 2)`).
    #[cfg(test)]
    pub(crate) fn deep_clone_for_tests(&self) -> Result<KvCache> {
        let cp_opt = |x: &Option<Array>| -> Result<Option<Array>> { x.as_ref().map(Array::try_copy).transpose() };
        let mat = if self.shared_trunk.is_some() {
            Some(self.export_shared_layers_at(self.len)?)
        } else {
            None
        };
        let src_layers = mat.as_deref().unwrap_or(&self.layers);
        let layers = src_layers
            .iter()
            .map(|l| match l {
                Some((k, v)) => Ok(Some((k.try_copy_plane()?, v.try_copy_plane()?))),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let linear = self
            .linear
            .iter()
            .map(|st| match st {
                Some(s) => Ok(Some(crate::linear::LinearState { conv: s.conv.try_copy()?, s: s.s.try_copy()? })),
                None => Ok(None),
            })
            .collect::<Result<_>>()?;
        let out = KvCache {
            deepseek41: None,
            config: self.config, dyadic: None, mla_sparse: Default::default(),
            layer_layouts: self.layer_layouts.clone(),
            ring_highwater: self.ring_highwater,
            layers,
            shared_trunk: None,
            trunk_len: 0,
            radix_owner_id: self.radix_owner_id,
            logical_views: std::sync::OnceLock::new(),
            allow_shared_trunk: self.allow_shared_trunk,
            tq4_boundary: self.tq4_boundary,
            linear,
            qwen4_idx_k: self.qwen4_idx_k.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_idx_pool: self.qwen4_idx_pool.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_ple_conv: self.qwen4_ple_conv.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.iter().map(cp_opt).collect::<Result<_>>()?,
            mla_kv: self.mla_kv.iter().map(cp_opt).collect::<Result<_>>()?,
            qwen4_capture_res_hc: self.qwen4_capture_res_hc,
            qwen4_last_res_hc: cp_opt(&self.qwen4_last_res_hc)?,
            in_spec_verify: false,
            capture_spec_steps: false,
            spec_steps: None,
            len: self.len,
            reserve: self.reserve,
            mm_pos: self.mm_pos.clone(),
            first_media_pos: self.first_media_pos,
            poisoned: self.poisoned,
        };
        crate::eval(&out.arrays())?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn crafted_kv_array_stream(shape: &[u64], axis: u8, kept: u64, nbytes: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.push(1u8); // present
        buf.push(0u8); // Dtype::F32
        buf.push(shape.len() as u8);
        for &d in shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.push(axis);
        buf.extend_from_slice(&kept.to_le_bytes());
        buf.extend_from_slice(&nbytes.to_le_bytes());
        buf
    }

    #[test]
    fn kv_array_rejects_huge_zero_sized_shape_without_hanging() -> Result<()> {
        let payload = crafted_kv_array_stream(&[1_000_000_000_000, 1, 0], 1, 0, 0);
        let mut reader = StateReader::new(payload.as_slice());
        let start = Instant::now();
        let res = reader.kv_array(Device::Cpu, None);
        let elapsed = start.elapsed();
        match res {
            Err(Error::InvalidArgument(msg)) => {
                assert!(msg.contains("exceeds 2^32-1"), "unexpected error: {msg}");
            }
            other => panic!("expected InvalidArgument shape rejection, got {other:?}"),
        }
        assert!(elapsed < Duration::from_millis(50), "kv_array took {elapsed:?}");

        // Valid zero-sized trimmed array short-circuits `saved_row == 0` without looping `outer` times.
        // Warm up the allocator once so the timing check measures `kv_array` rather than cold device init.
        let _ = Storage::alloc(4)?;
        let valid_empty = crafted_kv_array_stream(&[100_000_000, 1, 0], 1, 0, 0);
        let mut reader = StateReader::new(valid_empty.as_slice());
        let start = Instant::now();
        let Some(arr) = reader.kv_array(Device::Cpu, None)? else {
            panic!("expected Some(Array) for present zero-sized trimmed tensor");
        };
        let elapsed = start.elapsed();
        assert_eq!(arr.shape(), &[100_000_000, 1, 0]);
        assert!(elapsed < Duration::from_millis(50), "saved_row == 0 took {elapsed:?}");
        Ok(())
    }
}
