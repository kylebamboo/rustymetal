//! Version 2 KV state persistence for Block-H64 Stage-1 TurboQuant (`Tq4`, `TqK8V4`) caches:
//! tagged per-side planes (`0 = None`, `1 = Single`, `2 = Split { qs, meta }`), strict schema and
//! plane-kind validation against `KvCacheConfig` + boundary protection.

use super::{KvLayer, KvPlane};
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::kvcache::{KvCache, KvQuant};
use crate::{Device, Dtype, Error, Result};
use reference::tq4::{BLOCK, QS_WORDS_PER_BLOCK};
use std::io::{Read, Write};

const TAG_NONE: u8 = 0;
const TAG_SINGLE: u8 = 1;
const TAG_SPLIT_TQ4: u8 = 2;

/// Write one plane side in `v2` format (`0 = None`, `1 = Single`, `2 = Split { qs, meta }`).
fn write_plane_v2<W: Write>(
    w: &mut StateWriter<W>,
    plane: Option<&KvPlane>,
    pos: Option<(usize, usize)>,
) -> Result<()> {
    match plane {
        None => w.u8(TAG_NONE),
        Some(KvPlane::Single(a)) => {
            w.u8(TAG_SINGLE)?;
            w.array(Some(a), pos)
        }
        Some(KvPlane::Tq4 { qs, meta }) => {
            w.u8(TAG_SPLIT_TQ4)?;
            w.array(Some(qs), pos)?;
            w.array(Some(meta), pos)
        }
    }
}

/// Write all layer K/V stores in `v2` tagged-plane format (`Tq4`/`TqK8V4`).
pub(crate) fn write_layers_v2<W: Write>(
    w: &mut StateWriter<W>,
    layers: &[Option<KvLayer>],
    len: usize,
) -> Result<()> {
    let pos = Some((2usize, len));
    for l in layers {
        match (len, l) {
            (1.., Some((k, v))) => {
                write_plane_v2(w, Some(k), pos)?;
                write_plane_v2(w, Some(v), pos)?;
            }
            _ => {
                write_plane_v2(w, None, pos)?;
                write_plane_v2(w, None, pos)?;
            }
        }
    }
    Ok(())
}

fn read_plane_v2<R: Read>(
    r: &mut StateReader<R>,
    layer: usize,
    expected_len: usize,
    device: Device,
) -> Result<Option<KvPlane>> {
    let trim_len = (expected_len > 0).then_some(expected_len);
    match r.u8()? {
        TAG_NONE => Ok(None),
        TAG_SINGLE => {
            let a = r
                .kv_array(device, trim_len)?
                .ok_or_else(|| Error::Format(format!("KV state: missing Single plane at layer {layer}")))?;
            Ok(Some(KvPlane::Single(a)))
        }
        TAG_SPLIT_TQ4 => {
            let qs = r
                .kv_array(device, trim_len)?
                .ok_or_else(|| Error::Format(format!("KV state: missing tq4 qs plane at layer {layer}")))?;
            let meta = r
                .kv_array(device, trim_len)?
                .ok_or_else(|| Error::Format(format!("KV state: missing tq4 meta plane at layer {layer}")))?;
            Ok(Some(KvPlane::Tq4 { qs, meta }))
        }
        tag => Err(Error::Format(format!("KV state: unknown plane tag {tag} at layer {layer}"))),
    }
}

fn plane_mismatch_err(i: usize, hkv: usize, len: usize, d: usize) -> Error {
    let nb = d / BLOCK;
    let qw = nb * QS_WORDS_PER_BLOCK;
    Error::Format(format!(
        "KV state: tq4 layer {i} plane mismatch (expected qs U32 [1,{hkv},>={len},{qw}] + meta F16 [1,{hkv},>={len},{nb}])"
    ))
}

fn validate_tq4_plane(i: usize, plane: &KvPlane, expected_dims: Option<(usize, usize)>, len: usize) -> Result<()> {
    let (hkv_exp, d_exp) = match (expected_dims, plane) {
        (Some(dims), _) => dims,
        (None, KvPlane::Tq4 { qs, meta }) => {
            let hkv = if qs.ndim() == 4 { qs.shape()[1] } else { 0 };
            let d = if meta.ndim() == 4 { meta.shape()[3].saturating_mul(BLOCK) } else { 0 };
            (hkv, d)
        }
        (None, KvPlane::Single(a)) => {
            let hkv = if a.ndim() == 4 { a.shape()[1] } else { 0 };
            (hkv, 0)
        }
    };
    let KvPlane::Tq4 { qs, meta } = plane else {
        return Err(plane_mismatch_err(i, hkv_exp, len, d_exp));
    };
    if reference::tq4::check_head_dim(d_exp).is_err() {
        return Err(plane_mismatch_err(i, hkv_exp, len, d_exp));
    }
    let nb = d_exp / BLOCK;
    let qw = nb * QS_WORDS_PER_BLOCK;
    let ok = qs.dtype() == Dtype::U32
        && meta.dtype() == Dtype::F16
        && qs.ndim() == 4
        && meta.ndim() == 4
        && qs.shape()[0] == 1
        && meta.shape()[0] == 1
        && qs.shape()[1] == hkv_exp
        && meta.shape()[1] == hkv_exp
        && qs.shape()[2] >= len
        && meta.shape()[2] >= len
        && qs.shape()[2] == meta.shape()[2]
        && qs.shape()[3] == qw
        && meta.shape()[3] == nb;
    if !ok {
        return Err(plane_mismatch_err(i, hkv_exp, len, d_exp));
    }
    Ok(())
}

fn validate_single_plane(i: usize, plane: &KvPlane, expect_u32: bool, expected_dims: Option<(usize, usize)>, len: usize) -> Result<()> {
    let (hkv_exp, d_exp) = expected_dims.unwrap_or((0, 0));
    let KvPlane::Single(a) = plane else {
        return Err(plane_mismatch_err(i, hkv_exp, len, d_exp));
    };
    if a.ndim() != 4 || a.shape()[0] != 1 || a.shape()[2] < len {
        return Err(Error::Format("KV state: K/V store shorter than its length".into()));
    }
    if expect_u32 && a.dtype() != Dtype::U32 {
        return Err(plane_mismatch_err(i, hkv_exp, len, d_exp));
    }
    if let Some((hkv, d)) = expected_dims {
        if a.shape()[1] != hkv {
            return Err(plane_mismatch_err(i, hkv, len, d));
        }
        if expect_u32
            && a.shape()[3] != KvQuant::Q8.row_words(d, Dtype::BF16)
            && a.shape()[3] != KvQuant::Q8.row_words(d, Dtype::F32)
        {
            return Err(plane_mismatch_err(i, hkv, len, d));
        }
    }
    Ok(())
}

fn validate_layer_planes(
    i: usize,
    k: &KvPlane,
    v: &KvPlane,
    quant: Option<KvQuant>,
    expected_dims: Option<(usize, usize)>,
    len: usize,
) -> Result<()> {
    match quant {
        Some(KvQuant::Tq4) => {
            validate_tq4_plane(i, k, expected_dims, len)?;
            validate_tq4_plane(i, v, expected_dims, len)?;
        }
        Some(KvQuant::TqK8V4) => {
            validate_single_plane(i, k, true, expected_dims, len)?;
            validate_tq4_plane(i, v, expected_dims, len)?;
        }
        Some(KvQuant::Affine { .. }) => {
            validate_single_plane(i, k, true, expected_dims, len)?;
            validate_single_plane(i, v, true, expected_dims, len)?;
        }
        None => {
            validate_single_plane(i, k, false, expected_dims, len)?;
            validate_single_plane(i, v, false, expected_dims, len)?;
        }
    }
    Ok(())
}

/// Read and strictly validate all layer K/V stores in `v2` tagged-plane format in a single pass.
///
/// Validates normally against `cache.tq4_boundary` first. If and only if that fails AND every
/// layer strictly validates against `legacy_tq4_boundary` (still rejecting genuinely corrupt
/// files), returns `Ok((layers, true))` so the caller can rebuild a fresh cache with the
/// corrected boundary from the saved tokens.
pub(crate) fn read_layers_v2<R: Read>(
    cache: &KvCache,
    r: &mut StateReader<R>,
    n: usize,
    len: usize,
    device: Device,
    expected_dims: Option<(usize, usize)>,
    legacy_tq4_boundary: Option<(usize, usize)>,
) -> Result<(Vec<Option<KvLayer>>, bool)> {
    let legacy = legacy_tq4_boundary.filter(|&b| {
        b != cache.tq4_boundary()
            && cache.config().tq4_protect_boundaries
            && cache.config().quant.is_some_and(|q| q.is_tq4())
    });
    let mut layers = Vec::with_capacity(n);
    let mut cur_err: Option<Error> = None;
    let mut legacy_ok = legacy.is_some();
    for i in 0..n {
        let kp = read_plane_v2(r, i, len, device)?;
        let vp = read_plane_v2(r, i, len, device)?;
        match (kp, vp) {
            (None, None) => layers.push(None),
            (Some(k), Some(v)) => {
                if let Err(e) = validate_layer_planes(i, &k, &v, cache.effective_layer_quant(i), expected_dims, len)
                    && cur_err.is_none()
                {
                    cur_err = Some(e);
                }
                if legacy_ok
                    && let Some(lb) = legacy
                    && validate_layer_planes(
                        i,
                        &k,
                        &v,
                        cache.effective_layer_quant_for_boundary(i, lb),
                        expected_dims,
                        len,
                    )
                    .is_err()
                {
                    legacy_ok = false;
                }
                if !legacy_ok
                    && let Some(e) = cur_err
                {
                    return Err(e);
                }
                layers.push(Some((k, v)));
            }
            _ => {
                let (hkv, d) = expected_dims.unwrap_or((0, 0));
                return Err(plane_mismatch_err(i, hkv, len, d));
            }
        }
    }
    if let Some(e) = cur_err {
        if legacy_ok {
            return Ok((layers, true));
        }
        return Err(e);
    }
    Ok((layers, false))
}
