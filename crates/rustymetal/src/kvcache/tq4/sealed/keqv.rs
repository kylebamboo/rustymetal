//! Packed Gemma 4 rows share the unrotated K/V channels. The dense regions
//! retain the original inputs, including the raw rows at a fresh seal seam.

use super::{Attention, SealedPlane, attend_impl, ops, u32_of};
use crate::kvcache::{KvCache, KvPlane, KvQuant, tq4::KvLayer};
use crate::{Array, AttnImpl, Device, Error, Result};
use reference::tq4::{BLOCK, CodeWidth};

pub(crate) fn rotary_half(d: usize, frequencies: Option<&[f32]>) -> Option<usize> {
    let half = match frequencies {
        Some(frequencies) if frequencies.len() == d / 2 => {
            // Gemma stores frequency divisors. Positive infinity disables a pair.
            let end = frequencies.iter().position(|&divisor| divisor == f32::INFINITY).unwrap_or(frequencies.len());
            if frequencies[end..].iter().any(|&divisor| divisor != f32::INFINITY) {
                return None;
            }
            end
        }
        Some(_) => return None,
        None => d / 2,
    };
    half.is_multiple_of(BLOCK).then_some(half)
}

pub(in crate::kvcache::tq4) fn valid_geometry(d: usize, half: usize) -> bool {
    half <= d / 2 && half.is_multiple_of(BLOCK) && (half == 0 || (d / 2).is_multiple_of(BLOCK))
}

pub(super) fn seal_pair(
    cache: &KvCache,
    (k, v): (&mut SealedPlane, &mut SealedPlane),
    (live_k, live_v): (&Array, &Array),
    rows: usize,
    layer: u32,
    half: usize,
) -> Result<()> {
    let k_prefix = live_k.try_slice(2, 0, rows)?;
    let v_prefix = live_v.try_slice(2, 0, rows)?;
    let d = k_prefix.shape()[3];
    let middle = d / 2;
    // The packed row is [rotated K, shared unrotated V, rotary-channel V].
    let input = if half == 0 {
        v_prefix
    } else if half == middle {
        Array::try_concatenate(&[&k_prefix, &v_prefix], 3)?
    } else {
        Array::try_concatenate(&[
            &k_prefix.try_slice(3, 0, half)?,
            &k_prefix.try_slice(3, middle, middle + half)?,
            &v_prefix.try_slice(3, half, middle)?,
            &v_prefix.try_slice(3, middle + half, d)?,
            &v_prefix.try_slice(3, 0, half)?,
            &v_prefix.try_slice(3, middle, middle + half)?,
        ], 3)?
    };
    let packed = ops::seal_64(&input, layer, false, k.width)?;
    k.install_seal(cache, rows, packed)?;
    v.qs = k.qs.clone();
    v.meta = k.meta.clone();
    v.blk_mean = k.blk_mean.clone();
    v.sealed_len = k.sealed_len;
    k.finish_seal(live_k, rows)?;
    v.finish_seal(live_v, rows)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_append(
    cache: &KvCache, layer: usize, q: &Array, k: &Array, v: &Array,
    key_weight: &Array, frequencies: Option<&[f32]>, attn: AttnImpl, fast: bool,
) -> Result<Option<(Array, KvLayer)>> {
    let &[1, heads, rows, d] = k.shape() else {
        return Ok(None);
    };
    let Some(half) = rotary_half(d, frequencies) else { return Ok(None) };
    if !fast || !valid_geometry(d, half) || q.device() != Device::Gpu
        || cache.config().dyadic_sparse.is_some()
        || cache.effective_layer_quant(layer) != Some(KvQuant::SealedTq4)
        || !reference::tq4::SUPPORTED_HEAD_DIMS.contains(&d)
        || key_weight.size() != d
    {
        return Ok(None);
    }
    cache.check_attend_preconditions(rows, 0, attn)?;
    KvCache::release_prefill_scratch(rows);
    let id = u32_of(layer, "kv_source_layer")?;
    let k = cache.store_rows(k)?;
    let v = cache.store_rows(v)?;
    if k.shape() != v.shape() || k.device() != v.device() || k.dtype() != v.dtype() || heads == 0 || heads >= 65_536 {
        return Err(Error::InvalidArgument("sealed KV expects matching K/V inputs".into()));
    }
    if cache.in_spec_verify && rows > super::SEALED_VERIFY_MAX_ROWS {
        return Err(Error::Unsupported(super::ERR_SEALED_VERIFY.into()));
    }
    let (kb, vb) = match cache.layer_ref(layer) {
        Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) if k.rotary_half == Some(half) => (k.clone(), v.clone()),
        None if cache.is_empty() => {
            let mut kb = SealedPlane::empty_packed(&k, CodeWidth::Four, d + 2 * half)?;
            kb.rotary_half = Some(half);
            let vb = kb.clone();
            (kb, vb)
        }
        _ => return Ok(None),
    };
    let ((mut kb, sk), (mut vb, sv)) = (kb.append_pending(cache, &k)?, vb.append_pending(cache, &v)?);
    match (sk, sv) {
        (Some((k, n)), Some((v, m))) if n == m => seal_pair(cache, (&mut kb, &mut vb), (&k, &v), n, id, half)?,
        (None, None) => {}
        _ => return Err(Error::Internal("shared-plane sealed K/V row counts disagree".into())),
    }
    let out = attend_impl(q, &kb, &vb, id, cache.len(), 1.0, true, None, None, Some(key_weight))?;
    Ok(Some((out, (KvPlane::Sealed(kb), KvPlane::Sealed(vb)))))
}

pub(crate) fn attend_donor(
    q: &Array, k: &KvPlane, v: &KvPlane, layer: u32, offset: usize, fast: bool, key_weight: &Array,
) -> Result<Option<Array>> {
    match (k, v) {
        (KvPlane::Sealed(k), KvPlane::Sealed(v)) if k.rotary_half.is_some() => {
            attend_impl(q, k, v, layer, offset, 1.0, fast, None, None, Some(key_weight)).map(Some)
        }
        _ => Ok(None),
    }
}

pub(super) fn weight_index(p: Attention) -> usize {
    if p.fresh_start == 0 { 12 } else { 14 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::{KvCacheConfig, persist::{StateReader, StateWriter}, tq4::persist};
    use crate::Dtype;
    use reference::check::assert_max_diff_le;

    fn compare_cache(quant: KvQuant) -> KvCache {
        KvCache::new(1, KvCacheConfig { quant: Some(quant), ..Default::default() })
    }

    #[test]
    fn shared_plane_gate_and_two_plane_fallback() -> Result<()> {
        let d = 512;
        let mut divisors = vec![f32::INFINITY; d / 2];
        let q = Array::from_slice(&vec![0.0; d], &[1, 1, 1, d], Device::Gpu)?;
        let v = q.try_astype(Dtype::F16)?;
        assert_eq!(rotary_half(d, Some(&divisors)), Some(0));
        let c = compare_cache(KvQuant::SealedTq4);
        let run = |cache: &KvCache, divisors: &[f32], fast| try_append(
            cache, 0, &q, &v, &v, &q, Some(divisors), AttnImpl::Exact, fast,
        );
        let (_, (KvPlane::Sealed(k), _)) = run(&c, &divisors, true)?
            .ok_or_else(|| Error::Internal("missing zero-rotary shared plane".into()))? else {
            return Err(Error::Internal("expected sealed plane".into()));
        };
        assert_eq!(k.blk_mean.shape()[3], d);
        assert_eq!(k.rotary_half, Some(0));
        assert!(run(&c, &divisors, false)?.is_none());
        divisors[..64].fill(1.0);
        assert!(run(&compare_cache(KvQuant::TqK4V2), &divisors, true)?.is_none());
        assert!(run(&compare_cache(KvQuant::TqK3V2), &divisors, true)?.is_none());
        divisors[64] = 1.0;
        assert!(run(&c, &divisors, true)?.is_none());
        divisors[63] = f32::INFINITY;
        assert_eq!(rotary_half(d, Some(&divisors)), None);
        Ok(())
    }

    #[test]
    fn shared_plane_640_channels_matches_two_planes_after_position_2048() -> Result<()> {
        let (d, prefix, t) = (512, 2112, 33);
        let end = prefix + t;
        let device = Device::Gpu;
        let mut divisors = vec![f32::INFINITY; d / 2];
        divisors[..64].fill(1.0);
        let rope = |offset, rows| crate::llama4::scaled_tables_with_freqs(
            offset, rows, d, 1e6, &crate::rope::Scaling::None, Some(&divisors), end as u64, device,
        );
        let (cos, sin) = rope(0, end)?;
        let (qcos, qsin) = rope(prefix as u32, t)?;
        let mut rng = reference::rng::Rng::new(51);
        let weights: Vec<_> = (0..d).map(|_| rng.uniform(0.5, 1.5)).collect();
        let wk = Array::from_slice(&weights, &[d], device)?;
        let values: Vec<_> = (0..end * d).map(|_| rng.uniform(-0.25, 0.25)).collect();
        let queries: Vec<_> = (0..t * d).map(|_| rng.uniform(-0.15, 0.15)).collect();
        let head: Vec<_> = (0..d * 4).map(|_| rng.uniform(-0.05, 0.05)).collect();
        let projection = Array::from_slice(&head, &[d, 4], device)?;
        for (dtype, tol) in [(Dtype::F16, 1e-3), (Dtype::BF16, 1e-2)] {
            let v = Array::from_slice(&values, &[1, 1, end, d], device)?.try_astype(dtype)?;
            let weighted: Vec<_> = v.to_vec()?.into_iter().zip(weights.iter().cycle())
                .map(|(v, &w)| reference::ops::mul(v, w)).collect();
            let k = Array::from_slice(&weighted, v.shape(), device)?.try_astype(dtype)?.try_rope(&cos, &sin, false)?;
            let q = Array::from_slice(&queries, &[1, 1, t, d], device)?.try_astype(dtype)?.try_rope(&qcos, &qsin, false)?;
            let (mut shared, mut separate) = (compare_cache(KvQuant::SealedTq4), compare_cache(KvQuant::SealedTq4));
            let append = |c: &KvCache, q: &Array, k: &Array, v: &Array| {
                try_append(c, 0, q, k, v, &wk, Some(&divisors), AttnImpl::Exact, true)?
                    .ok_or_else(|| Error::Internal("eligible Gemma 4 shared plane did not dispatch".into()))
            };
            let (kp, vp) = (k.try_slice(2, 0, prefix)?, v.try_slice(2, 0, prefix)?);
            let (_, pair) = append(&shared, &kp, &kp, &vp)?;
            let independent = separate.append_kv_layer(0, &kp, &vp)?;
            shared.commit(vec![Some(pair)], vec![None], prefix);
            separate.commit(vec![Some(independent)], vec![None], prefix);
            for cache in [&shared, &separate] {
                crate::eval(&cache.arrays())?;
            }
            for rows in [1, t] {
                let q = q.try_slice(2, 0, rows)?;
                let (kn, vn) = (k.try_slice(2, prefix, prefix + rows)?, v.try_slice(2, prefix, prefix + rows)?);
                let (got, pair) = append(&shared, &q, &kn, &vn)?;
                let (KvPlane::Sealed(ks), KvPlane::Sealed(vs)) = &pair else {
                    return Err(Error::Internal("expected sealed pair".into()));
                };
                assert_eq!(ks.blk_mean.shape()[3], 640);
                assert_eq!(ks.fresh.is_some(), rows == t);
                if rows == t {
                    let donor = attend_donor(&q, &pair.0, &pair.1, 0, prefix, true, &wk)?
                        .ok_or_else(|| Error::Internal("expected shared-plane donor attention".into()))?;
                    assert_eq!(donor.to_bits()?, got.to_bits()?);
                }
                assert_eq!(ks.qs.ptr_id(), vs.qs.ptr_id());
                assert_eq!(ks.meta.ptr_id(), vs.meta.ptr_id());
                assert_eq!(ks.blk_mean.ptr_id(), vs.blk_mean.ptr_id());
                let (want, independent) = separate.attend_window_mode(0, &q, &kn, &vn, 1.0, 0, AttnImpl::Exact, true)?;
                let (KvPlane::Sealed(ki), KvPlane::Sealed(vi)) = &independent else {
                    return Err(Error::Internal("expected independent sealed pair".into()));
                };
                let packed_bytes = |p: &SealedPlane| [&p.qs, &p.meta, &p.blk_mean]
                    .into_iter().map(|a| a.size() * a.dtype().size()).sum::<usize>();
                assert_eq!(8 * packed_bytes(ks), 5 * (packed_bytes(ki) + packed_bytes(vi)));
                let logits = |out: &Array| out.try_astype(Dtype::F32)?.try_reshape(&[rows, d])?
                    .try_matmul_f32(&projection)?.to_vec();
                assert_max_diff_le(&logits(&got)?, &logits(&want)?, tol, "shared-plane high-position logit parity");

                let mut writer = StateWriter::new(Vec::new());
                persist::write_sealed(&mut writer, ks, vs, prefix + rows)?;
                let (bytes, _) = writer.finish()?;
                let mut reader = StateReader::new(bytes.as_slice());
                assert_eq!(reader.u8()?, persist::TAG_SEALED);
                let (k, v) = persist::read_sealed(&mut reader, device, Some(KvQuant::SealedTq4), prefix + rows, false)?;
                reader.finish()?;
                let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (k, v) else {
                    return Err(Error::Internal("expected restored sealed pair".into()));
                };
                assert_eq!(k.rotary_half, Some(64));
                assert_eq!(k.qs.ptr_id(), v.qs.ptr_id());
                // The single-row append has no fresh seam to serialize.
                if rows == 1 {
                    let restored = attend_impl(&q, &k, &v, 0, prefix, 1.0, true, None, None, Some(&wk))?;
                    assert_eq!(restored.to_bits()?, got.to_bits()?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn shared_plane_preserves_infinite_sink_bits() -> Result<()> {
        let (d, rows) = (512, 33);
        let q = Array::from_slice(&vec![0.0; rows * d], &[1, 1, rows, d], Device::Gpu)?;
        let k = q.try_astype(Dtype::BF16)?;
        let mut x = vec![0.0; rows * d];
        x[0] = f32::INFINITY;
        x[1] = 1.0 / 4096.0;
        let v = Array::from_slice(&x, q.shape(), Device::Gpu)?.try_astype(Dtype::BF16)?;
        let weight = Array::from_slice(&vec![1.0; d], &[d], Device::Gpu)?;
        let divisors = vec![f32::INFINITY; d / 2];
        let cache = compare_cache(KvQuant::SealedTq4);
        let (out, _) = try_append(&cache, 0, &q, &k, &v, &weight, Some(&divisors), AttnImpl::Exact, true)?
            .ok_or_else(|| Error::Internal("expected shared prefill sink path".into()))?;
        let expected: Vec<_> = x[..d].iter().map(|x| x.to_bits()).collect();
        assert_eq!(out.try_slice(2, 0, 1)?.to_bits()?, expected);
        Ok(())
    }
}
