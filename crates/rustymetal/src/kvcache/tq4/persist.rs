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
        Some(KvPlane::Sealed(_)) => Err(Error::Internal("sealed KV requires a v3 state".into())),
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
        (None, KvPlane::Sealed(_)) => return Err(plane_mismatch_err(i, 0, len, 0)),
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
        Some(_) => return Err(Error::Format("sealed KV requires a v3 state".into())),
        None => {
            validate_single_plane(i, k, false, expected_dims, len)?;
            validate_single_plane(i, v, false, expected_dims, len)?;
        }
    }
    Ok(())
}

/// Read and strictly validate all layer K/V stores in `v2` tagged-plane format in a single pass.
///
/// Validates normally against `cache.tq4_boundary` first. When `len > 0` and legacy recognition is
/// enabled, any missing `(None, None)` layer on a masked attention slot is rejected immediately
/// before accepting either layout (preserving empty non-attention slots). If and only if
/// current-boundary validation fails AND every layer strictly validates against `legacy_tq4`, drops
/// hydrated legacy layer buffers and returns `Ok((Vec::new(), true))` so the caller can rebuild a
/// fresh cache with the corrected boundary from the saved tokens.
pub(crate) fn read_layers_v2<R: Read>(
    cache: &KvCache,
    r: &mut StateReader<R>,
    n: usize,
    len: usize,
    device: Device,
    expected_dims: Option<(usize, usize)>,
    legacy_tq4: Option<((usize, usize), &[bool])>,
) -> Result<(Vec<Option<KvLayer>>, bool)> {
    let legacy = legacy_tq4.filter(|&(b, _)| {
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
            (None, None) => {
                if len > 0
                    && let Some((_, attn_mask)) = legacy
                    && attn_mask.get(i).copied().unwrap_or(false)
                {
                    let (hkv, d) = expected_dims.unwrap_or((0, 0));
                    return Err(plane_mismatch_err(i, hkv, len, d));
                }
                if cur_err.is_none() {
                    layers.push(None);
                }
            }
            (Some(k), Some(v)) => {
                if let Err(e) = validate_layer_planes(i, &k, &v, cache.effective_layer_quant(i), expected_dims, len)
                    && cur_err.is_none()
                {
                    cur_err = Some(e);
                    layers.clear();
                }
                if legacy_ok
                    && let Some((lb, _)) = legacy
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
                if cur_err.is_none() {
                    layers.push(Some((k, v)));
                }
            }
            _ => {
                let (hkv, d) = expected_dims.unwrap_or((0, 0));
                return Err(plane_mismatch_err(i, hkv, len, d));
            }
        }
    }
    if let Some(e) = cur_err {
        if legacy_ok {
            return Ok((Vec::new(), true));
        }
        return Err(e);
    }
    Ok((layers, false))
}

pub(crate) const TAG_SEALED: u8 = 3;

pub(crate) type SlotGeometry = (usize, usize, Dtype);

pub(crate) fn slot_geometry(model: &crate::nn::LlamaModel, cfg: super::KvCacheConfig) -> Vec<Option<SlotGeometry>> {
    let dtype = cfg.store_dt(model.activation_dtype());
    model.tq4_attention_slot_mask().into_iter().enumerate().map(|(i, attn)| {
        attn.then(|| {
            let (h, d) = if let Some(g) = &model.gemma4 {
                let d = if g.config.is_swa[i] { g.config.head_dim_swa } else { g.config.head_dim_global };
                (g.config.num_kv_heads_per_layer[i], d)
            } else {
                (model.config.num_kv_heads, model.config.head_dim)
            };
            (h, d, dtype)
        })
    }).collect()
}

pub(crate) fn validate_slots(layers: &[Option<KvLayer>], slots: &[Option<SlotGeometry>], len: usize) -> Result<()> {
    for (i, (layer, expected)) in layers.iter().zip(slots).enumerate() {
        if len > 0 && expected.is_some() && layer.is_none() {
            return Err(Error::Format(format!("KV state: missing required attention plane at layer {i}")));
        }
        if let Some((k, v)) = layer {
            for p in [k, v] {
                let a = match p {
                    KvPlane::Sealed(p) => &p.sinks,
                    KvPlane::Single(a) => a,
                    _ => return Err(Error::Format("KV state: unexpected v3 plane".into())),
                };
                if a.shape()[0] != 1 || *expected != Some((a.shape()[1], a.shape()[3], a.dtype())) {
                    return Err(Error::Format(format!("KV state: plane geometry disagrees with model at layer {i}")));
                }
            }
        }
    }
    Ok(())
}

/// Scrub rejected physical rows in a serialized SWA plane. The saved rows can end
/// before a rejected span if the append crossed the first wrap.
pub(crate) fn scrub_ring_rows(bytes: &mut [u8], rows: usize, row_bytes: usize, excluded: &[(usize, usize)]) {
    for head in bytes.chunks_exact_mut(rows * row_bytes) {
        for &(start, count) in excluded {
            head[start.min(rows) * row_bytes..(start + count).min(rows) * row_bytes].fill(0);
        }
    }
}

pub(crate) fn write_sealed<W: Write>(
    w: &mut StateWriter<W>, k: &super::sealed::SealedPlane, v: &super::sealed::SealedPlane, len: usize,
) -> Result<()> {
    k.verify_prefix(len)?;
    v.verify_prefix(len)?;
    use reference::tq4::{SEAL_ROWS, SINK_ROWS};
    let tail_len = len.saturating_sub(SINK_ROWS + k.sealed_len);
    w.u8(TAG_SEALED)?;
    w.usize(k.sealed_len)?;
    w.usize(tail_len)?;
    w.u8(k.width as u8)?;
    w.u8(v.width as u8 | if k.rotary_half.is_some() { 0x80 } else { 0 })?;
    if let Some(half) = k.rotary_half {
        w.usize(half)?;
    }
    let rows = [len.min(SINK_ROWS), k.sealed_len, k.sealed_len, k.sealed_len / SEAL_ROWS, tail_len];
    for (side, p) in [k, v].into_iter().enumerate() {
        for (i, (a, rows)) in p.arrays().into_iter().zip(rows).enumerate() {
            if side == 0 || k.rotary_half.is_none() || i == 0 || i == 4 {
                w.array(Some(a), Some((2, rows)))?;
            }
        }
    }
    Ok(())
}

pub(crate) fn read_sealed<R: Read>(
    r: &mut StateReader<R>, device: Device, quant: Option<KvQuant>, len: usize, dyadic_sparse: bool,
) -> Result<KvLayer> {
    use reference::tq4::{SEAL_ROWS, SINK_ROWS, TAIL_ROWS};
    let bad = || Error::Format("KV state: invalid sealed profile or plane geometry".into());
    let (kw, vw) = quant.and_then(KvQuant::sealed_widths).ok_or_else(bad)?;
    let (sealed_len, tail_len) = (r.usize()?, r.usize()?);
    if !sealed_len.is_multiple_of(SEAL_ROWS) || tail_len > TAIL_ROWS
        || sealed_len.checked_add(tail_len) != Some(len.saturating_sub(SINK_ROWS))
        || r.u8()? != kw as u8
    {
        return Err(bad());
    }
    let value_tag = r.u8()?;
    let rotary_half = match value_tag {
        tag if tag == vw as u8 => None,
        tag if tag == vw as u8 | 0x80 && kw == vw => Some(r.usize()?),
        _ => return Err(bad()),
    };
    if rotary_half.is_some() && dyadic_sparse {
        return Err(Error::Format("KV state: dyadic sparse attention does not support shared-plane sealed KV".into()));
    }
    let mut take = |width: reference::tq4::CodeWidth, alias: Option<&super::sealed::SealedPlane>|
        -> Result<super::sealed::SealedPlane> {
        let mut read = |rows| r.sealed_array(device, rows)?.ok_or_else(bad);
        let sinks = read(len.min(SINK_ROWS))?;
        let (qs, meta, blk_mean) = match alias {
            Some(k) => (k.qs.clone(), k.meta.clone(), k.blk_mean.clone()),
            None => (read(sealed_len)?, read(sealed_len)?, read(sealed_len / SEAL_ROWS)?),
        };
        let tail = read(tail_len)?;
        let &[1, h, SINK_ROWS, d] = sinks.shape() else { return Err(bad()); };
        let &[1, _, rows, _] = qs.shape() else { return Err(bad()); };
        if reference::tq4::check_head_dim(d).is_err()
            || rotary_half.is_some_and(|half| !super::sealed::keqv::valid_geometry(d, half))
        {
            return Err(bad());
        }
        let packed_d = d + 2 * rotary_half.unwrap_or(0);
        if h == 0 || rows < sealed_len
            || rows == 0 || !rows.is_multiple_of(SEAL_ROWS)
            || qs.shape() != [1, h, rows, packed_d * width as usize / 32] || qs.dtype() != Dtype::U32
            || meta.shape() != [1, h, rows, packed_d / BLOCK] || meta.dtype() != Dtype::F16
            || blk_mean.shape() != [1, h, rows / SEAL_ROWS, packed_d] || blk_mean.dtype() != Dtype::F16
            || tail.shape() != [1, h, TAIL_ROWS, d] || tail.dtype() != sinks.dtype()
            || !matches!(sinks.dtype(), Dtype::F16 | Dtype::BF16)
        {
            return Err(bad());
        }
        Ok(super::sealed::SealedPlane { sinks, qs, meta, blk_mean, tail, sealed_len, tail_len, width, fresh: None, rotary_half })
    };
    let k = take(kw, None)?;
    let v = take(vw, rotary_half.map(|_| &k))?;
    if k.sinks.shape() != v.sinks.shape() || k.sinks.dtype() != v.sinks.dtype() || k.qs.shape()[2] != v.qs.shape()[2] {
        return Err(bad());
    }
    Ok((KvPlane::Sealed(k), KvPlane::Sealed(v)))
}

#[cfg(test)]
mod tests {
    use super::super::tests::tiny_gqa_model;
    use crate::alloc::{clear_cache, command_buffers, fault};
    use crate::kvcache::persist::{StateReader, StateWriter};
    use crate::kvcache::{KvCacheConfig, KvPlane, KvQuant};
    use crate::serve::profile::CoopChunkPolicy;
    use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};
    use crate::{Array, Device, Error, Result};
    use reference::rng::Rng;

    #[test]
    fn sealed_v3_refuses_wrong_model_geometry_and_missing_required_plane() -> Result<()> {
        let m = tiny_gqa_model(1, 64, Device::Cpu);
        let cfg = KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..Default::default() };
        let tokens = [3u32; 84];
        let fingerprint = model_fingerprint(&m, &cfg, "sealed-geometry")?;
        let mut live = m.new_cache_with(cfg)?;
        m.forward(&tokens, &mut live, true)?.eval()?;
        let baseline = encode_state(Vec::new(), "slot", &fingerprint, &tokens, &live, None)?.0;
        live.layers[0] = None;
        let missing = encode_state(Vec::new(), "slot", &fingerprint, &tokens, &live, None)?.0;
        assert!(matches!(decode_state(missing.as_slice(), &fingerprint, &m, cfg, None),
            Err(Error::Format(s)) if s == "KV state: missing required attention plane at layer 0"));

        for dim in [128, 64] {
            let bad = tiny_gqa_model(1, dim, Device::Cpu);
            let mut wrong = bad.new_cache_with(cfg)?;
            bad.forward(&tokens, &mut wrong, true)?.eval()?;
            if dim == 64 {
                let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = wrong.layers[0].as_mut() else {
                    panic!("missing sealed test plane");
                };
                for p in [k, v] {
                    p.sinks = p.sinks.try_astype(crate::Dtype::F16)?;
                    p.tail = p.tail.try_astype(crate::Dtype::F16)?;
                }
            }
            let wrong = encode_state(Vec::new(), "slot", &fingerprint, &tokens, &wrong, None)?.0;
            assert!(matches!(decode_state(wrong.as_slice(), &fingerprint, &m, cfg, None),
                Err(Error::Format(s)) if s == "KV state: plane geometry disagrees with model at layer 0"));
        }
        decode_state(baseline.as_slice(), &fingerprint, &m, cfg, None)?;

        let model = tiny_gqa_model(2, 64, Device::Cpu);
        let mut live = model.new_cache_with(cfg)?;
        live.layer_layouts[1] = crate::kvcache::LayerLayout::SwaRing { window: 16, ring: 128 };
        let input = Array::from_slice(&vec![0.5f32; 2 * tokens.len() * 64], &[1, 2, tokens.len(), 64], Device::Cpu)?
            .try_astype(crate::Dtype::BF16)?;
        let full = live.append_kv_layer(0, &input, &input)?;
        let local = live.append_kv_layer(1, &input, &input)?;
        live.commit(vec![Some(full), Some(local)], vec![None; 2], tokens.len());
        let save = |cache: &crate::kvcache::KvCache| -> Result<Vec<u8>> {
            let mut w = StateWriter::new(Vec::new());
            cache.write_state(&mut w)?;
            Ok(w.finish()?.0)
        };
        let baseline = save(&live)?;
        let slots = super::slot_geometry(&model, cfg);
        for forge_k in [true, false] {
            let mut forged = model.new_cache_with(cfg)?;
            forged.layer_layouts.clone_from(&live.layer_layouts);
            let mut original = StateReader::new(baseline.as_slice());
            forged.read_state(&mut original, Device::Cpu)?;
            original.finish()?;
            let Some((KvPlane::Single(k), KvPlane::Single(v))) = forged.layers[1].as_mut() else {
                panic!("missing SWA test plane");
            };
            let plane = if forge_k { k } else { v };
            let [_, h, rows, d] = *plane.shape() else { panic!("unexpected SWA test plane rank") };
            *plane = plane.try_broadcast_to(&[2, h, rows, d])?;
            let payload = save(&forged)?;
            let mut r = StateReader::new(payload.as_slice());
            assert!(matches!(live.read_state_versioned_with_legacy(3, &mut r, Device::Cpu, None, None, Some(&slots)),
                Err(Error::Format(s)) if s == "KV state: plane geometry disagrees with model at layer 1"));
            assert_eq!(save(&live)?, baseline);
        }
        Ok(())
    }

    /// Checksummed nonempty legacy saves missing a required attention layer (`(None, None)`) must
    /// be rejected immediately instead of masked by legacy rebuild or accepted as current (including
    /// when all distinguishing boundary slots are omitted: Nanbeige slots `2` and `5` together, or
    /// the lone attention slot `1` on Nemotron-H `FAF`, while intact saves with empty non-attention
    /// slots still migrate).
    #[test]
    fn legacy_tq4_restore_rejects_missing_attention_layer_and_allows_non_attention_nones() -> Result<()> {
        let pre = [2u32, 5, 7, 11];
        // 1. Looped Nanbeige (6 logical attention layers): missing layer 1, layer 3, or BOTH
        //    distinguishing boundary slots 2 and 5 together.
        let mut nb = tiny_gqa_model(3, 64, Device::Cpu);
        nb.nanbeige = Some(crate::nanbeige::NanbeigeLoop::new(3, 2, false)?);
        nb.config.num_layers = 6;
        for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
            let fp = model_fingerprint(&nb, &cfg, "nb-miss")?;
            let mut old_c = nb.new_cache_with(cfg)?;
            old_c.set_tq4_boundary_for_test((0, 2));
            let _ = nb.forward(&pre, &mut old_c, true)?;
            for drop_layers in [&[1usize][..], &[3], &[2, 5]] {
                let saved: Vec<_> = drop_layers.iter().map(|&idx| (idx, old_c.layers[idx].take())).collect();
                let (buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &old_c, None)?;
                for (idx, layer) in saved {
                    old_c.layers[idx] = layer;
                }
                assert!(
                    matches!(decode_state(buf.as_slice(), &fp, &nb, cfg, None), Err(Error::Format(_))),
                    "nanbeige {qmode:?}: missing required attention layer(s) {drop_layers:?} must fail"
                );
            }
        }

        // 2. Nemotron-H `FAFAF` (attention at 1 and 3; non-attention Nones at 0, 2, 4).
        let mut nh = tiny_gqa_model(0, 64, Device::Cpu);
        let (v, d, h, hkv, hd, f) = (nh.config.vocab_size, nh.config.hidden_size, nh.config.num_heads, nh.config.num_kv_heads, 64, nh.config.intermediate_size);
        let mut r = Rng::new(0x7052);
        let mut mk_lin = |o: usize, k: usize| -> Result<crate::nn::Linear> {
            let s = 1.0 / (k as f32).sqrt();
            let vals: Vec<f32> = (0..o * k).map(|_| r.uniform(-s, s)).collect();
            Ok(crate::nn::Linear::Dense { w: Array::from_slice(&vals, &[o, k], Device::Cpu)?, bias: None })
        };
        let norm = crate::nn::RmsNorm::new(Array::from_slice(&vec![1.0f32; d], &[d], Device::Cpu)?, 1e-6);
        nh.embed = crate::nn::Embedding::device(mk_lin(v, d)?, true);
        nh.norm = norm.clone();
        nh.f32_residual = true;
        let mk_mlp = |mk_lin: &mut dyn FnMut(usize, usize) -> Result<crate::nn::Linear>| -> Result<crate::nemotron_h::NhBlock> {
            Ok(crate::nemotron_h::NhBlock { norm: norm.clone(), mixer: crate::nemotron_h::NhMixer::Mlp { up: mk_lin(f, d)?, down: mk_lin(d, f)? } })
        };
        let mk_attn = |mk_lin: &mut dyn FnMut(usize, usize) -> Result<crate::nn::Linear>| -> Result<crate::nemotron_h::NhBlock> {
            Ok(crate::nemotron_h::NhBlock {
                norm: norm.clone(),
                mixer: crate::nemotron_h::NhMixer::Attention(crate::nn::Attention {
                    qkv: crate::nn::Projections::new(vec![mk_lin(h * hd, d)?, mk_lin(hkv * hd, d)?, mk_lin(hkv * hd, d)?])?,
                    o: mk_lin(d, h * hd)?, q_norm: None, k_norm: None, output_gate: false,
                }),
            })
        };
        let nh_layers = vec![mk_mlp(&mut mk_lin)?, mk_attn(&mut mk_lin)?, mk_mlp(&mut mk_lin)?, mk_attn(&mut mk_lin)?, mk_mlp(&mut mk_lin)?];
        nh.config.num_layers = 5;
        nh.nemotron_h = Some(Box::new(crate::nemotron_h::NemotronHExtra {
            config: crate::nemotron_h::NemotronHConfig {
                mamba: None, lfm2: None,
                kinds: vec![
                    crate::nemotron_h::NhKind::Mlp, crate::nemotron_h::NhKind::Attention,
                    crate::nemotron_h::NhKind::Mlp, crate::nemotron_h::NhKind::Attention,
                    crate::nemotron_h::NhKind::Mlp,
                ],
                ff: vec![f, 0, f, 0, f], num_experts: 0, num_experts_per_tok: 0, norm_topk_prob: false, routed_scale: 1.0,
            },
            layers: nh_layers,
        }));
        assert_eq!(nh.tq4_boundary(), Some((1, 3)));
        assert_eq!(nh.legacy_tq4_boundary(), Some((0, 4)));
        assert_eq!(nh.tq4_attention_slot_mask(), vec![false, true, false, true, false]);

        let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() };
        let fp = model_fingerprint(&nh, &cfg, "nh-fafaf")?;
        let mut old_c = nh.new_cache_with(cfg)?;
        old_c.set_tq4_boundary_for_test((0, 4));
        let _ = nh.forward(&pre, &mut old_c, true)?;
        let (ok_buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &old_c, None)?;
        let (restored, _) = decode_state(ok_buf.as_slice(), &fp, &nh, cfg, None)?;
        assert_eq!(restored.cache.tq4_boundary(), (1, 3));
        assert!(restored.cache.stores(1).is_some() && restored.cache.stores(3).is_some());

        for drop_attn in [&[1usize][..], &[3], &[1, 3]] {
            let saved: Vec<_> = drop_attn.iter().map(|&idx| (idx, old_c.layers[idx].take())).collect();
            let (bad_buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &old_c, None)?;
            for (idx, layer) in saved {
                old_c.layers[idx] = layer;
            }
            assert!(
                matches!(decode_state(bad_buf.as_slice(), &fp, &nh, cfg, None), Err(Error::Format(_))),
                "nemotron_h FAFAF: missing required attention slot(s) {drop_attn:?} must fail"
            );
        }

        // 3. Nemotron-H `FAF` (lone attention slot at 1; non-attention Nones at 0 and 2):
        //    omitting slot 1 removes the only distinguishing slot between `(0, 2)` and `(1, 1)`
        //    and must still be rejected while intact `FAF` migrates cleanly.
        let mut faf = tiny_gqa_model(0, 64, Device::Cpu);
        faf.embed = crate::nn::Embedding::device(mk_lin(v, d)?, true);
        faf.norm = norm.clone();
        faf.f32_residual = true;
        let faf_layers = vec![mk_mlp(&mut mk_lin)?, mk_attn(&mut mk_lin)?, mk_mlp(&mut mk_lin)?];
        faf.config.num_layers = 3;
        faf.nemotron_h = Some(Box::new(crate::nemotron_h::NemotronHExtra {
            config: crate::nemotron_h::NemotronHConfig {
                mamba: None, lfm2: None,
                kinds: vec![
                    crate::nemotron_h::NhKind::Mlp,
                    crate::nemotron_h::NhKind::Attention,
                    crate::nemotron_h::NhKind::Mlp,
                ],
                ff: vec![f, 0, f], num_experts: 0, num_experts_per_tok: 0, norm_topk_prob: false, routed_scale: 1.0,
            },
            layers: faf_layers,
        }));
        assert_eq!(faf.tq4_boundary(), Some((1, 1)));
        assert_eq!(faf.legacy_tq4_boundary(), Some((0, 2)));
        assert_eq!(faf.tq4_attention_slot_mask(), vec![false, true, false]);

        for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let faf_cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
            let faf_fp = model_fingerprint(&faf, &faf_cfg, "nh-faf")?;
            let mut faf_old = faf.new_cache_with(faf_cfg)?;
            faf_old.set_tq4_boundary_for_test((0, 2));
            let _ = faf.forward(&pre, &mut faf_old, true)?;
            let (ok_buf, _) = encode_state(Vec::new(), "slot", &faf_fp, &pre, &faf_old, None)?;
            let (restored, _) = decode_state(ok_buf.as_slice(), &faf_fp, &faf, faf_cfg, None)?;
            assert_eq!(restored.cache.tq4_boundary(), (1, 1));
            assert!(restored.cache.stores(1).is_some());

            let saved = faf_old.layers[1].take();
            let (bad_buf, _) = encode_state(Vec::new(), "slot", &faf_fp, &pre, &faf_old, None)?;
            faf_old.layers[1] = saved;
            assert!(
                matches!(decode_state(bad_buf.as_slice(), &faf_fp, &faf, faf_cfg, None), Err(Error::Format(_))),
                "nemotron_h FAF {qmode:?}: missing lone attention slot 1 must fail"
            );
        }
        Ok(())
    }

    /// Multi-chunk legacy TQ4 restore drops all legacy buffers BEFORE replay (`bytes() == 0`,
    /// `arrays().is_empty()`), honors the serving prefill chunk cap (`min(prefill_chunk,
    /// mem_ceiling)`), replays in bounded chunks under a tight thread-local allocation bound,
    /// and matches a fresh corrected-boundary cache 0-ULP on subsequent append.
    #[test]
    fn legacy_tq4_restore_drops_old_buffers_and_replays_in_bounded_chunks() -> Result<()> {
        let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        clear_cache();
        let mut nb = tiny_gqa_model(3, 64, Device::Gpu);
        nb.nanbeige = Some(crate::nanbeige::NanbeigeLoop::new(3, 2, false)?);
        nb.config.num_layers = 6;
        let pre: Vec<u32> = (1..=12).collect();
        let cont = [13u32, 17];
        let cfg = KvCacheConfig {
            quant: Some(KvQuant::Tq4),
            tq4_protect_boundaries: true,
            prefill_chunk: Some(4),
            ..Default::default()
        };
        assert_eq!(CoopChunkPolicy::replay_prefill_chunk(&nb, cfg, pre.len()), 4);
        let big_cfg = KvCacheConfig { prefill_chunk: Some(8192), ..cfg };
        assert!(CoopChunkPolicy::replay_prefill_chunk(&nb, big_cfg, pre.len()) <= 2048);

        let fp = model_fingerprint(&nb, &cfg, "nb-chunk")?;
        let (legacy_buf, kv_only_buf) = {
            let mut old_c = nb.new_cache_with(cfg)?;
            old_c.set_tq4_boundary_for_test((0, 2));
            let _ = nb.forward(&pre, &mut old_c, true)?;
            crate::eval(&old_c.arrays())?;
            let (buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &old_c, None)?;
            let mut sw = StateWriter::new(Vec::new());
            old_c.write_state(&mut sw)?;
            let (kv_buf, _) = sw.finish()?;
            (buf, kv_buf)
        };

        // 1. Direct proof: legacy recognition retains ZERO legacy Metal buffers before replay.
        let mask = nb.tq4_attention_slot_mask();
        let mut probe = nb.new_cache_with(cfg)?;
        let mut sr = StateReader::new(kv_only_buf.as_slice());
        let matched = probe.read_state_versioned_with_legacy(
            2, &mut sr, Device::Gpu, Some((nb.config.num_kv_heads, nb.config.head_dim)), Some(((0, 2), &mask)), None,
        )?;
        let _ = sr.finish()?;
        assert!(matched, "expected legacy boundary match");
        assert_eq!(probe.len(), pre.len());
        assert_eq!(probe.bytes(), 0, "legacy read must release all legacy buffers before replay");
        assert!(probe.arrays().is_empty(), "legacy read must retain zero array handles");

        // 2. Reference fresh single-cache chunked prefill.
        let mut fresh = nb.new_cache_with(cfg)?;
        for ch in pre.chunks(4) {
            let _ = nb.forward(ch, &mut fresh, true)?;
            crate::eval(&fresh.arrays())?;
        }
        let fresh_bytes = fresh.bytes();
        let want = nb.forward(&cont, &mut fresh, true)?.to_bits()?;
        drop(fresh);
        clear_cache();

        // 3. Multi-chunk legacy restore: measure thread-local allocation count and verify bounded
        //    replay succeeds under exact tight allocation limit (and fails cleanly at budget - 1).
        let a0 = fault::count();
        let cb0 = command_buffers();
        let (mut restored, _) = decode_state(legacy_buf.as_slice(), &fp, &nb, cfg, None)?;
        let cb_delta = command_buffers() - cb0;
        let alloc_budget = fault::count() - a0;
        assert_eq!(restored.cache.tq4_boundary(), (0, 5));
        assert_eq!(restored.cache.len(), pre.len());
        assert_eq!(restored.cache.bytes(), fresh_bytes);
        assert!(cb_delta >= 3, "expected >= 3 chunked replay command buffers, got {cb_delta}");
        let got = nb.forward(&cont, &mut restored.cache, true)?.to_bits()?;
        assert_eq!(got, want, "multi-chunk legacy restore append diverged");
        drop(restored);
        clear_cache();

        fault::fail_after(alloc_budget);
        let tight_ok = decode_state(legacy_buf.as_slice(), &fp, &nb, cfg, None);
        fault::clear();
        let (mut tight_restored, _) = tight_ok?;
        assert_eq!(tight_restored.cache.tq4_boundary(), (0, 5));
        assert_eq!(nb.forward(&cont, &mut tight_restored.cache, true)?.to_bits()?, want);
        drop(tight_restored);
        clear_cache();

        if alloc_budget > 0 {
            fault::fail_after(alloc_budget - 1);
            let tight_oom = decode_state(legacy_buf.as_slice(), &fp, &nb, cfg, None);
            fault::clear();
            assert!(tight_oom.is_err(), "expected OOM failure below exact thread-local budget");
        }
        Ok(())
    }
}
