//! Block-H64 Stage-1 TurboQuant (`Tq4`, `TqK8V4`) KV cache runtime, dual-plane SoA storage,
//! static T2/T1 dispatch, `PagedKvPool` helpers, and `v2` persistence.

use super::{KvCache, KvCacheConfig, KvLayout, KvQuant, u32_of};
use crate::array::{Array, invalid};
use crate::{AttnImpl, AttnMask, Device, Dtype, Error, ExecMode, Result};
use std::collections::HashSet;
use std::sync::Arc;

pub(crate) mod dyadic;
pub(crate) mod paged_sealed;
pub(crate) mod encode;
pub(crate) mod load;
pub(crate) mod ops;
pub(crate) mod persist;
pub(crate) mod sealed;
#[cfg(test)]
mod packing_tests;
#[cfg(test)]
mod tests;

pub(crate) use encode::encode_gpu;
pub(crate) use ops::run_cpu;

/// Pinned SWA / `--kv-window` / `--context-shift` refusal string (`approved-spec.md` §3).
pub(crate) const ERR_SWA_WINDOW_SHIFT: &str =
    "kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1";
/// Pinned non-causal vision span refusal string (`approved-spec.md` §3).
pub(crate) const ERR_VISION_NONCAUSAL: &str =
    "kv_tq4: non-causal vision image spans over TQ4 KV cache are not supported in Slice 1";
/// Pinned `AttnMask::BidirectionalWindow` refusal string (`approved-spec.md` §3).
pub(crate) const ERR_BI_WINDOW: &str =
    "kv_tq4: AttnMask::BidirectionalWindow is not supported (use dense attention)";
/// Pinned 4-plane paged pool donation refusal string (`approved-spec.md` §3).
pub(crate) const ERR_PAGED_DONATION: &str =
    "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool (qs/meta) are live";

/// One side (K or V) of a KV cache layer: either a single tensor (dense float or packed `Q8`/`Q4`
/// `U32`) or SoA split-plane Block-H64 TurboQuant (`qs: U32`, `meta: F16`).
#[derive(Clone, Debug)]
pub enum KvPlane {
    Single(Array),
    Tq4 { qs: Array, meta: Array },
    Sealed(sealed::SealedPlane),
}

/// Per-layer `(K, V)` plane pair stored in [`KvCache`] and [`super::KvSharedPrefix`].
pub(crate) type KvLayer = (KvPlane, KvPlane);

impl KvPlane {
    /// Physical row count along axis 2 (`qs.shape()[2]` for `Tq4`).
    pub fn rows(&self) -> usize {
        match self {
            Self::Single(a) => a.shape()[2],
            Self::Tq4 { qs, .. } => qs.shape()[2],
            Self::Sealed(p) => reference::tq4::SINK_ROWS + p.sealed_len + p.tail_len,
        }
    }

    /// Physical device hosting this plane.
    pub fn device(&self) -> Device {
        match self {
            Self::Single(a) => a.device(),
            Self::Tq4 { qs, .. } => qs.device(),
            Self::Sealed(p) => p.sinks.device(),
        }
    }

    /// True if this plane is split-plane `Tq4`.
    pub fn is_tq4(&self) -> bool {
        matches!(self, Self::Tq4 { .. })
    }

    /// Borrow the underlying single array if `Single`.
    pub fn as_single(&self) -> Option<&Array> {
        match self {
            Self::Single(a) => Some(a),
            _ => None,
        }
    }

    /// Borrow `(qs, meta)` if `Tq4`.
    pub fn as_tq4(&self) -> Option<(&Array, &Array)> {
        match self {
            Self::Single(_) | Self::Sealed(_) => None,
            Self::Tq4 { qs, meta } => Some((qs, meta)),
        }
    }

    /// Push all backing [`Array`] references for `eval` / byte accounting.
    pub(crate) fn push_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            Self::Single(a) => out.push(a),
            Self::Tq4 { qs, meta } => {
                out.push(qs);
                out.push(meta);
            }
            Self::Sealed(p) => out.extend(p.arrays()),
        }
    }

    /// Verify all backing arrays hold at least `min_rows` along axis 2 (and `qs[2] == meta[2]`).
    pub(crate) fn verify_rows(&self, min_rows: usize) -> Result<()> {
        match self {
            Self::Single(a) => {
                if a.ndim() != 4 || a.shape()[2] < min_rows {
                    return Err(Error::Internal("KV store shorter than rewind prefix".into()));
                }
            }
            Self::Tq4 { qs, meta } => {
                if qs.ndim() != 4 || meta.ndim() != 4 || qs.shape()[2] != meta.shape()[2] || qs.shape()[2] < min_rows {
                    return Err(Error::Internal("KV store shorter than rewind prefix".into()));
                }
            }
            Self::Sealed(p) => p.verify_prefix(min_rows)?,
        }
        Ok(())
    }

    /// Add distinct `Storage` buffer bytes of this plane to `seen`.
    pub(crate) fn add_unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let mut total = 0usize;
        let mut add = |a: &Array| {
            if let Some(s) = a.storage()
                && seen.insert(Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        };
        match self {
            Self::Single(a) => add(a),
            Self::Tq4 { qs, meta } => {
                add(qs);
                add(meta);
            }
            Self::Sealed(p) => p.arrays().into_iter().for_each(add),
        }
        total
    }

    /// True iff `self` and `other` share every backing node exclusively (`ptr_id` match and
    /// `donatable(2, 1)` on every plane).
    pub(crate) fn shares_exclusively_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(m), Self::Single(s)) => m.ptr_id() == s.ptr_id() && m.donatable(2, 1),
            (Self::Tq4 { qs: mq, meta: mm }, Self::Tq4 { qs: sq, meta: sm }) => {
                mq.ptr_id() == sq.ptr_id()
                    && mm.ptr_id() == sm.ptr_id()
                    && mq.donatable(2, 1)
                    && mm.donatable(2, 1)
            }
            _ => false,
        }
    }

    /// True iff every backing buffer can be donated in-place for `PagedWriteTx::commit`.
    pub(crate) fn paged_donatable(&self) -> bool {
        let ok = |a: &Array| a.donatable(2, 1) && a.offset() == 0 && a.is_row_major();
        match self {
            Self::Single(a) => ok(a),
            Self::Tq4 { qs, meta } => ok(qs) && ok(meta),
            Self::Sealed(_) => false,
        }
    }

    /// Single-block CoW copy across every backing plane of a `PagedKvPool`.
    pub(crate) fn paged_copy_block(&self, old_id: u32, new_id: u32) -> Result<Self> {
        match self {
            Self::Single(a) => Ok(Self::Single(Array::try_paged_kv_copy_block(a, old_id, new_id)?)),
            Self::Tq4 { qs, meta } => Ok(Self::Tq4 {
                qs: Array::try_paged_kv_copy_block(qs, old_id, new_id)?,
                meta: Array::try_paged_kv_copy_block(meta, old_id, new_id)?,
            }),
            Self::Sealed(_) => Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        }
    }

    /// Deep-copy backing buffers into independent single-owner arrays (test helper).
    #[cfg(test)]
    pub(crate) fn try_copy_plane(&self) -> Result<Self> {
        match self {
            Self::Single(a) => Ok(Self::Single(a.try_copy()?)),
            Self::Tq4 { qs, meta } => Ok(Self::Tq4 { qs: qs.try_copy()?, meta: meta.try_copy()? }),
            Self::Sealed(_) => Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        }
    }
}

/// Pinned refusal helper for non-causal vision image spans over TQ4 KV caches.
pub(crate) fn check_vision_noncausal(k: &KvPlane, v: &KvPlane) -> Result<()> {
    if k.is_tq4() || v.is_tq4() || matches!(k, KvPlane::Sealed(_)) || matches!(v, KvPlane::Sealed(_)) {
        return Err(Error::Unsupported(ERR_VISION_NONCAUSAL.into()));
    }
    Ok(())
}

/// Extract single-plane `(K, V)` arrays for non-causal vision spans, failing closed on TQ4 planes.
pub(crate) fn single_planes_for_vision<'a>(k: &'a KvPlane, v: &'a KvPlane) -> Result<(&'a Array, &'a Array)> {
    check_vision_noncausal(k, v)?;
    match (k.as_single(), v.as_single()) {
        (Some(ka), Some(va)) => Ok((ka, va)),
        _ => Err(Error::Unsupported(ERR_VISION_NONCAUSAL.into())),
    }
}

/// Pinned refusal helper for `AttnMask::BidirectionalWindow` on TQ4 attention ops.
pub(crate) fn check_mask(mask: AttnMask) -> Result<(bool, u32)> {
    match mask {
        AttnMask::None => Ok((false, 0)),
        AttnMask::Causal { offset, window: 0 } => Ok((true, offset)),
        AttnMask::Causal { .. } => Err(Error::Unsupported(ERR_SWA_WINDOW_SHIFT.into())),
        AttnMask::BidirectionalWindow { .. } => Err(Error::Unsupported(ERR_BI_WINDOW.into())),
    }
}

/// Static, deterministic dispatch target for contiguous TQ4 / TqK8V4 attention.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tq4Dispatch {
    /// Tier T1 Split-K FlashDecode (`msl/fast/flash_decode_tq4_t1.metal`, GPU `t <= 16`).
    T1FlashDecode,
    /// Decode + T1 `simdgroup_matrix` Flash Prefill + `R_V^T` (`GPU`, `fast_attn`, `t >= 17`).
    T1FlashPrefillDecoded,
    /// Decode + T2 Flash Prefill + `R_V^T` (`AttnImpl::Flash`, `t > 4`, zero score scratch).
    T2FlashPrefillDecoded,
    /// Tier T2 Exact SoA TQ4 attention (`msl/kv_tq4.metal`, 0-ULP GPU == CPU).
    T2Exact,
}

/// Pure static dispatch rule for contiguous TQ4 / TqK8V4 attention (locked by unit test).
pub(crate) fn select_tq4_dispatch(
    fast_attn: bool,
    device: Device,
    attn: AttnImpl,
    t: usize,
    d: usize,
) -> Tq4Dispatch {
    if fast_attn
        && device == Device::Gpu
        && t <= 16
        && matches!(d, 64 | 128 | 256 | 512)
    {
        Tq4Dispatch::T1FlashDecode
    } else if fast_attn
        && device == Device::Gpu
        && t >= crate::eval::fast_attn::T1_FLASH_MIN_TQ
        && matches!(d, 64 | 128 | 256 | 512)
    {
        Tq4Dispatch::T1FlashPrefillDecoded
    } else if attn == AttnImpl::Flash && t > crate::eval::params::ATTN_DECODE_MAX_TQ {
        Tq4Dispatch::T2FlashPrefillDecoded
    } else {
        Tq4Dispatch::T2Exact
    }
}

/// Append a single 4-D buffer (`Single`, `qs`, or `meta`) in full-history mode.
fn append_full_buf(
    buf: Option<&Array>,
    new: &Array,
    offset: usize,
    need: usize,
    target: usize,
    reserve: usize,
    reusable: bool,
) -> Result<Array> {
    if reusable && let Some(b) = buf {
        return Array::try_write_slice(b, new, 2, offset);
    }
    let (hkv, w) = (new.shape()[1], new.shape()[3]);
    let zero = if new.dtype() == Dtype::U32 {
        Array::from_indices(&[0], &[1, 1, 1, 1], new.device())?
    } else {
        Array::scalar(0.0, new.device())?.try_astype(new.dtype())?
    };
    let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
    let _ = reserve;
    if old == offset {
        let mut parts = Vec::with_capacity(3);
        if let Some(b) = buf.filter(|_| old > 0) {
            parts.push(b.try_slice(2, 0, old)?);
        }
        parts.push(new.clone());
        if target > need {
            parts.push(zero.try_broadcast_to(&[1, hkv, target - need, w])?);
        }
        let refs: Vec<&Array> = parts.iter().collect();
        return Array::try_concatenate(&refs, 2);
    }
    let zeros = zero.try_broadcast_to(&[1, hkv, target, w])?.try_contiguous()?;
    let base = match buf {
        Some(b) if offset > 0 => Array::try_write_slice(&zeros, &b.try_slice(2, 0, old)?, 2, 0)?,
        _ => zeros,
    };
    Array::try_write_slice(&base, new, 2, offset)
}

/// Append encoded `(new_qs, new_meta)` onto an existing optional `KvPlane::Tq4`, enforcing
/// `qs[2] == meta[2]` and checking `is_shared_beyond(2)` on BOTH planes before in-place reuse.
fn append_tq4_plane(
    prev: Option<&KvPlane>,
    new_qs: &Array,
    new_meta: &Array,
    offset: usize,
    need: usize,
    target: usize,
    reserve: usize,
) -> Result<KvPlane> {
    let (pq, pm) = match prev {
        Some(KvPlane::Tq4 { qs, meta }) => (Some(qs), Some(meta)),
        None => (None, None),
        Some(_) => {
            return Err(Error::Internal("KV cache layer changed from Single to Tq4".into()));
        }
    };
    let reusable = match (pq, pm) {
        (Some(bq), Some(bm)) => {
            bq.shape()[2] == bm.shape()[2]
                && bq.shape()[2] >= need
                && (reserve == 0 || bq.shape()[2] >= target)
                && (bq.shape()[2] <= target || (!bq.is_shared_beyond(2) && !bm.is_shared_beyond(2)))
        }
        _ => false,
    };
    let qs = append_full_buf(pq, new_qs, offset, need, target, reserve, reusable)?;
    let meta = append_full_buf(pm, new_meta, offset, need, target, reserve, reusable)?;
    Ok(KvPlane::Tq4 { qs, meta })
}

/// Append `k, v` (`[1, Hkv, T, D]`) into a TQ4 or TqK8V4 layer `i`.
pub(crate) fn append_kv_tq4(
    cache: &KvCache,
    i: usize,
    qmode: KvQuant,
    k: &Array,
    v: &Array,
) -> Result<KvLayer> {
    let (offset, t) = (cache.len(), k.shape()[2]);
    let need = offset + t;
    let target = cache.rows_at(need);
    let reserve = cache.reserve_hint();
    let layer_u32 = u32_of(i, "kv_source_layer")?;
    let (pk, pv) = match cache.layer_ref(i) {
        Some((a, b)) => (Some(a), Some(b)),
        None => (None, None),
    };
    let k_plane = match qmode {
        KvQuant::Tq4 => {
            let (k_qs, k_meta) = Array::try_kv_tq4_encode(k, layer_u32, false)?;
            append_tq4_plane(pk, &k_qs, &k_meta, offset, need, target, reserve)?
        }
        KvQuant::TqK8V4 => {
            let kn = k.try_kv_quantize(KvQuant::Q8)?;
            let prev_k = match pk {
                Some(KvPlane::Single(a)) => Some(a),
                None => None,
                Some(_) => {
                    return Err(Error::Internal("KV cache TqK8V4 K layer changed from Tq4 to Single".into()));
                }
            };
            let reusable = prev_k.is_some_and(|b| {
                b.shape()[2] >= need
                    && (reserve == 0 || b.shape()[2] >= target)
                    && (b.shape()[2] <= target || !b.is_shared_beyond(2))
            });
            KvPlane::Single(append_full_buf(prev_k, &kn, offset, need, target, reserve, reusable)?)
        }
        other => return Err(Error::Internal(format!("append_kv_tq4 called for {other:?}"))),
    };
    let (v_qs, v_meta) = Array::try_kv_tq4_encode(v, layer_u32, true)?;
    let v_plane = append_tq4_plane(pv, &v_qs, &v_meta, offset, need, target, reserve)?;
    Ok((k_plane, v_plane))
}

/// Attend `q` over contiguous TQ4 or TqK8V4 stores `(kb, vb)` for `kv_source_layer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_tq4_stores(
    q: &Array,
    kb: &KvPlane,
    vb: &KvPlane,
    kv_source_layer: u32,
    offset: usize,
    t: usize,
    scale: f32,
    attn: AttnImpl,
    fast_attn: bool,
) -> Result<Array> {
    let d = q.shape()[3];
    reference::tq4::check_head_dim(d).map_err(Error::Unsupported)?;
    let need = offset + t;
    let off32 = u32_of(offset, "context")?;
    let Some((v_qs, v_meta)) = vb.as_tq4() else {
        return Err(Error::Internal("attend_tq4_stores: V plane is not Tq4".into()));
    };
    let hkv = v_qs.shape()[1];
    let hkv32 = u32_of(hkv, "kv heads")?;
    let dispatch = select_tq4_dispatch(fast_attn, q.device(), attn, t, d);
    match dispatch {
        Tq4Dispatch::T1FlashDecode => {
            let vqs_s = v_qs.try_slice(2, 0, need)?;
            let vm_s = v_meta.try_slice(2, 0, need)?;
            match kb {
                KvPlane::Sealed(_) => Err(Error::Internal("sealed KV passed to legacy TQ4 dispatch".into())),
                KvPlane::Tq4 { qs: k_qs, meta: k_meta } => {
                    let kqs_s = k_qs.try_slice(2, 0, need)?;
                    let km_s = k_meta.try_slice(2, 0, need)?;
                    Array::try_fast_tq4_flash_decode(
                        q, &kqs_s, Some(&km_s), &vqs_s, &vm_s, scale, AttnMask::Causal { offset: off32, window: 0 }, kv_source_layer, false,
                    )
                }
                KvPlane::Single(k_q8) => {
                    let kq8_s = k_q8.try_slice(2, 0, need)?;
                    Array::try_fast_tq4_flash_decode(
                        q, &kq8_s, None, &vqs_s, &vm_s, scale, AttnMask::Causal { offset: off32, window: 0 }, kv_source_layer, true,
                    )
                }
            }
        }
        Tq4Dispatch::T1FlashPrefillDecoded | Tq4Dispatch::T2FlashPrefillDecoded => {
            let v_dec = Array::try_kv_tq4_decode(&v_qs.try_slice(2, 0, need)?, &v_meta.try_slice(2, 0, need)?, q.dtype())?;
            let (q_eff, k_dec) = match kb {
                KvPlane::Sealed(_) => return Err(Error::Internal("sealed KV passed to legacy TQ4 dispatch".into())),
                KvPlane::Tq4 { qs: k_qs, meta: k_meta } => (
                    Array::try_kv_tq4_rotate(q, kv_source_layer, hkv32, false, false)?,
                    Array::try_kv_tq4_decode(&k_qs.try_slice(2, 0, need)?, &k_meta.try_slice(2, 0, need)?, q.dtype())?,
                ),
                KvPlane::Single(k_q8) => (
                    q.clone(),
                    Array::try_kv_dequantize(&k_q8.try_slice(2, 0, need)?, d, KvQuant::Q8, q.dtype())?,
                ),
            };
            let mask = AttnMask::Causal { offset: off32, window: 0 };
            let o_tilde = if dispatch == Tq4Dispatch::T1FlashPrefillDecoded {
                Array::try_fast_flash_attention(&q_eff, &k_dec, &v_dec, scale, mask)?
            } else {
                Array::try_flash_attention(&q_eff, &k_dec, &v_dec, scale, mask)?
            };
            Array::try_kv_tq4_rotate(&o_tilde, kv_source_layer, hkv32, true, true)
        }
        Tq4Dispatch::T2Exact => {
            let vqs_s = v_qs.try_slice(2, 0, need)?;
            let vm_s = v_meta.try_slice(2, 0, need)?;
            match kb {
                KvPlane::Sealed(_) => Err(Error::Internal("sealed KV passed to legacy TQ4 dispatch".into())),
                KvPlane::Tq4 { qs: k_qs, meta: k_meta } => {
                    let kqs_s = k_qs.try_slice(2, 0, need)?;
                    let km_s = k_meta.try_slice(2, 0, need)?;
                    Array::try_kv_tq4_attention(q, &kqs_s, Some(&km_s), &vqs_s, &vm_s, scale, off32, kv_source_layer, false)
                }
                KvPlane::Single(k_q8) => {
                    let kq8_s = k_q8.try_slice(2, 0, need)?;
                    Array::try_kv_tq4_attention(q, &kq8_s, None, &vqs_s, &vm_s, scale, off32, kv_source_layer, true)
                }
            }
        }
    }
}

/// Bytes of one physical block in a [`super::PagedKvPool`] layer for `(k_plane, v_plane)`.
pub(crate) fn paged_layer_block_bytes(k: &KvPlane, v: &KvPlane) -> usize {
    let one = |a: &Array| {
        let s = a.shape();
        s[1].saturating_mul(s[2]).saturating_mul(s[3]).saturating_mul(a.dtype().size())
    };
    let plane_bytes = |p: &KvPlane| match p {
        KvPlane::Single(a) => one(a),
        KvPlane::Tq4 { qs, meta } => one(qs).saturating_add(one(meta)),
        KvPlane::Sealed(p) => p.arrays().into_iter().map(one).fold(0, usize::saturating_add),
    };
    plane_bytes(k).saturating_add(plane_bytes(v))
}

/// Allocate zero-initialised per-layer `(k_pool, v_pool)` planes for [`super::PagedKvPool`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_paged_planes(
    layers: usize,
    num_blocks: usize,
    hkv: usize,
    block_size: usize,
    head_dim: usize,
    dtype: Dtype,
    device: Device,
    quant: Option<KvQuant>,
    tq4_protect_boundaries: bool,
) -> Result<(Vec<KvPlane>, Vec<KvPlane>)> {
    if let Some(q) = quant {
        match q {
            KvQuant::Tq4 | KvQuant::TqK8V4 => {
                reference::tq4::check_head_dim(head_dim).map_err(Error::Unsupported)?;
                let max_layer = u64::try_from(layers - 1).unwrap_or(u64::MAX);
                let max_head = hkv.saturating_sub(1) as u64;
                let max_blk = (head_dim / reference::tq4::BLOCK).saturating_sub(1) as u64;
                reference::tq4::seed_key(max_layer, max_head, max_blk, 1).map_err(invalid)?;
            }
            KvQuant::Affine { .. } => {
                return Err(Error::Unsupported("paged_kv: only full-mode non-quantised KV is supported".into()));
            }
            _ => return Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        }
    }
    let zero_f = Array::from_slice(&[0.0f32], &[1], device)?.try_astype(dtype)?;
    let zero_u32 = Array::from_indices(&[0], &[1], device)?;
    let zero_f16 = Array::from_slice(&[0.0f32], &[1], device)?.try_astype(Dtype::F16)?;
    let cfg = KvCacheConfig { quant, tq4_protect_boundaries, ..Default::default() };
    let mut k_pool = Vec::with_capacity(layers);
    let mut v_pool = Vec::with_capacity(layers);
    for l in 0..layers {
        let lq = cfg.layer_quant(l, layers);
        let mk_tq4 = || -> Result<KvPlane> {
            let qs = zero_u32.try_broadcast_to(&[num_blocks, hkv, block_size, head_dim / 8])?.try_contiguous()?;
            let meta = zero_f16.try_broadcast_to(&[num_blocks, hkv, block_size, head_dim / 64])?.try_contiguous()?;
            Ok(KvPlane::Tq4 { qs, meta })
        };
        let mk_q8 = || -> Result<KvPlane> {
            let rw = KvQuant::Q8.row_words(head_dim, dtype);
            Ok(KvPlane::Single(zero_u32.try_broadcast_to(&[num_blocks, hkv, block_size, rw])?.try_contiguous()?))
        };
        let mk_dense = || -> Result<KvPlane> {
            Ok(KvPlane::Single(zero_f.try_broadcast_to(&[num_blocks, hkv, block_size, head_dim])?.try_contiguous()?))
        };
        let (kp, vp) = match lq {
            None => (mk_dense()?, mk_dense()?),
            Some(KvQuant::Affine { .. }) => (mk_q8()?, mk_q8()?),
            Some(KvQuant::Tq4) => (mk_tq4()?, mk_tq4()?),
            Some(KvQuant::TqK8V4) => (mk_q8()?, mk_tq4()?),
            _ => return Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        };
        let mut refs = Vec::with_capacity(4);
        kp.push_arrays(&mut refs);
        vp.push_arrays(&mut refs);
        crate::eval(&refs)?;
        k_pool.push(kp);
        v_pool.push(vp);
    }
    Ok((k_pool, v_pool))
}

/// Scatter-write `[1, Hkv, t, D]` into one layer's pending `(k_plane, v_plane)` in `PagedWriteTx`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_write_layer_planes(
    layer: usize,
    k_plane: &KvPlane,
    v_plane: &KvPlane,
    k_dt: &Array,
    v_dt: &Array,
    bids: &Array,
    block_size: usize,
    start_pos: usize,
    quant: Option<KvQuant>,
) -> Result<(KvPlane, KvPlane)> {
    let layer_u32 = u32_of(layer, "kv_source_layer")?;
    let write_side = |plane: &KvPlane, x: &Array, is_v: bool| -> Result<KvPlane> {
        match plane {
            KvPlane::Single(pool) => {
                let src = if quant.is_some() { x.try_kv_quantize(KvQuant::Q8)? } else { x.clone() };
                Ok(KvPlane::Single(Array::try_paged_kv_write(pool, &src, bids, block_size, start_pos)?))
            }
            KvPlane::Tq4 { qs, meta } => {
                let (nq, nm) = Array::try_kv_tq4_encode(x, layer_u32, is_v)?;
                Ok(KvPlane::Tq4 {
                    qs: Array::try_paged_kv_write(qs, &nq, bids, block_size, start_pos)?,
                    meta: Array::try_paged_kv_write(meta, &nm, bids, block_size, start_pos)?,
                })
            }
            KvPlane::Sealed(_) => Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        }
    };
    Ok((write_side(k_plane, k_dt, false)?, write_side(v_plane, v_dt, true)?))
}

/// Whether gathering and decoding/dequantising one sequence's K+V planes to dense `dt` fits
/// `KV_PREFILL_SCRATCH` (`128 MiB`).
pub(crate) fn paged_prefill_fits(hkv: usize, seq_len: usize, d: usize, dt: Dtype) -> bool {
    seq_len > 0
        && 2usize
            .checked_mul(hkv)
            .and_then(|n| n.checked_mul(seq_len))
            .and_then(|n| n.checked_mul(d))
            .and_then(|n| n.checked_mul(dt.size()))
            .is_some_and(|bytes| bytes <= super::KV_PREFILL_SCRATCH)
}

fn gather_paged_seq(
    pool: &Array,
    seq: &super::PagedSeqView<'_>,
    num_blocks: usize,
    block_size: usize,
    dev: Device,
) -> Result<Array> {
    let (hkv, w) = (pool.shape()[1], pool.shape()[3]);
    let n_blks = seq.len().div_ceil(block_size);
    let idx = Array::from_indices(&seq.blocks()[..n_blks], &[n_blks], dev)?;
    pool.try_reshape(&[num_blocks, hkv * block_size * w])?
        .try_take_rows(&idx)?
        .try_reshape(&[n_blks, hkv, block_size, w])?
        .try_transpose(&[1, 0, 2, 3])?
        .try_contiguous()?
        .try_reshape(&[1, hkv, n_blks * block_size, w])?
        .try_slice(2, 0, seq.len())
}

/// Dispatch paged attention over a TQ4, TqK8V4, or boundary-protected Q8 layer in [`super::PagedKvPool`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_attention_layer_tq4(
    layer: usize,
    k_plane: &KvPlane,
    v_plane: &KvPlane,
    q: &Array,
    block_table: &Array,
    seq_lens: &Array,
    offsets: &Array,
    scale: f32,
    block_size: usize,
    attn: AttnImpl,
    exec_mode: ExecMode,
    seqs: &[super::PagedSeqView<'_>],
    offsets_slice: &[u32],
    num_blocks: usize,
) -> Result<Array> {
    let fast = exec_mode == ExecMode::Fast && q.device() == Device::Gpu;
    if q.ndim() != 4 || q.shape()[0] != seqs.len() {
        return Err(invalid(format!("paged_kv: q shape {:?} must be 4-D with batch {}", q.shape(), seqs.len())));
    }
    let layer_u32 = u32_of(layer, "kv_source_layer")?;
    let (tq, d) = (q.shape()[2], q.shape()[3]);
    if attn == AttnImpl::Flash && d > crate::flash::MAX_D {
        return Err(Error::Unsupported(format!(
            "paged_kv: --attn flash requires head_dim <= 512 (got {d})"
        )));
    }
    let t1_d = matches!(d, 64 | 128 | 256 | 512);
    match (k_plane, v_plane) {
        (KvPlane::Tq4 { qs: k_qs, .. }, KvPlane::Tq4 { qs: v_qs, meta: v_meta })
        | (KvPlane::Single(k_qs), KvPlane::Tq4 { qs: v_qs, meta: v_meta }) => {
            let k_q8 = matches!(k_plane, KvPlane::Single(_));
            let k_meta_opt = match k_plane {
                KvPlane::Tq4 { meta, .. } => Some(meta),
                _ => None,
            };
            let hkv = v_qs.shape()[1];
            let use_t1_prefill = fast && t1_d && tq >= 17;
            let use_t2_flash_prefill = !fast && attn == AttnImpl::Flash && tq > 4;
            if fast && t1_d && tq <= 16 {
                Array::try_fast_tq4_flash_decode_paged(
                    q, k_qs, k_meta_opt, v_qs, v_meta, block_table, seq_lens, offsets, scale, block_size, layer_u32, k_q8,
                )
            } else if (use_t1_prefill || use_t2_flash_prefill)
                && seqs.iter().all(|s| paged_prefill_fits(hkv, s.len(), d, q.dtype()))
            {
                let hkv32 = u32_of(hkv, "kv heads")?;
                let mut outs = Vec::with_capacity(seqs.len());
                for (s, (seq, &off)) in seqs.iter().zip(offsets_slice).enumerate() {
                    let end = (off as u64).saturating_add(tq as u64);
                    if use_t1_prefill {
                        crate::eval::fast_attn::check_t1_logical_endpoint(seq.len() as u64)?;
                        crate::eval::fast_attn::check_t1_logical_endpoint(end)?;
                    }
                    if end > seq.len() as u64 {
                        return Err(invalid(format!(
                            "paged_kv: offset {off} + tq {tq} exceeds seq.len {}",
                            seq.len()
                        )));
                    }
                    let qs = q.try_slice(0, s, s + 1)?;
                    let v_qs_s = gather_paged_seq(v_qs, seq, num_blocks, block_size, q.device())?;
                    let v_meta_s = gather_paged_seq(v_meta, seq, num_blocks, block_size, q.device())?;
                    let v_dec = Array::try_kv_tq4_decode(&v_qs_s, &v_meta_s, q.dtype())?;
                    let (q_eff, k_dec) = if let Some(k_meta) = k_meta_opt {
                        let k_qs_s = gather_paged_seq(k_qs, seq, num_blocks, block_size, q.device())?;
                        let k_meta_s = gather_paged_seq(k_meta, seq, num_blocks, block_size, q.device())?;
                        (
                            Array::try_kv_tq4_rotate(&qs, layer_u32, hkv32, false, false)?,
                            Array::try_kv_tq4_decode(&k_qs_s, &k_meta_s, q.dtype())?,
                        )
                    } else {
                        let k_q8_s = gather_paged_seq(k_qs, seq, num_blocks, block_size, q.device())?;
                        (qs, Array::try_kv_dequantize(&k_q8_s, d, KvQuant::Q8, q.dtype())?)
                    };
                    let mask = AttnMask::Causal { offset: off, window: 0 };
                    let o_tilde = if use_t1_prefill {
                        Array::try_fast_flash_attention(&q_eff, &k_dec, &v_dec, scale, mask)?
                    } else {
                        Array::try_flash_attention(&q_eff, &k_dec, &v_dec, scale, mask)?
                    };
                    outs.push(Array::try_kv_tq4_rotate(&o_tilde, layer_u32, hkv32, true, true)?);
                }
                if outs.len() == 1 {
                    Ok(outs.swap_remove(0))
                } else {
                    let refs: Vec<&Array> = outs.iter().collect();
                    Array::try_concatenate(&refs, 0)
                }
            } else {
                Array::try_kv_tq4_attention_paged(
                    q, k_qs, k_meta_opt, v_qs, v_meta, block_table, seq_lens, offsets, scale, block_size, layer_u32, k_q8,
                )
            }
        }
        (KvPlane::Single(k_q8), KvPlane::Single(v_q8)) => {
            let hkv = k_q8.shape()[1];
            let mut outs = Vec::with_capacity(seqs.len());
            for (s, (seq, &off)) in seqs.iter().zip(offsets_slice).enumerate() {
                let ks = gather_paged_seq(k_q8, seq, num_blocks, block_size, q.device())?;
                let vs = gather_paged_seq(v_q8, seq, num_blocks, block_size, q.device())?;
                let qs = q.try_slice(0, s, s + 1)?;
                let o = if fast && t1_d && tq <= crate::eval::params::T1_DECODE_SPLITK_MAX_TQ {
                    Array::try_fast_flash_attention_q8(&qs, &ks, &vs, scale, AttnMask::Causal { offset: off, window: 0 })?
                } else if fast
                    && t1_d
                    && tq >= crate::eval::fast_attn::T1_FLASH_MIN_TQ
                    && paged_prefill_fits(hkv, seq.len(), d, q.dtype())
                {
                    let k_dec = Array::try_kv_dequantize(&ks, d, KvQuant::Q8, q.dtype())?;
                    let v_dec = Array::try_kv_dequantize(&vs, d, KvQuant::Q8, q.dtype())?;
                    Array::try_fast_flash_attention(&qs, &k_dec, &v_dec, scale, AttnMask::Causal { offset: off, window: 0 })?
                } else {
                    Array::try_kv_attention_with(&qs, &ks, &vs, scale, off, KvLayout::FULL, Some(KvQuant::Q8), attn)?
                };
                outs.push(o);
            }
            if outs.len() == 1 {
                Ok(outs.swap_remove(0))
            } else {
                let refs: Vec<&Array> = outs.iter().collect();
                Array::try_concatenate(&refs, 0)
            }
        }
        (KvPlane::Sealed(_), _) | (_, KvPlane::Sealed(_)) => Err(Error::Unsupported(sealed::ERR_SEALED_PAGED.into())),
        (KvPlane::Tq4 { .. }, KvPlane::Single(_)) => {
            Err(Error::Internal("paged_kv: unexpected Tq4 K with Single V".into()))
        }
    }
}
