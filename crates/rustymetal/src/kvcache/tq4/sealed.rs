//! Three-region global KV storage. Temporal blocks are sealed independently for K and V.

use super::{KvLayer, KvPlane, u32_of};
use crate::array::{Array, Prim};
use crate::kvcache::{KvCache, KvCacheConfig, KvDims, KvEstimate, KvQuant, KvUse};
use crate::{Dtype, Error, Result};
use reference::tq4::{BLOCK, CodeWidth, SEAL_ROWS, SINK_ROWS, TAIL_ROWS};

pub(crate) mod keqv;
pub(crate) mod ops;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod verify_tests;

pub(crate) const ERR_SEALED_REWIND: &str = "KV rewind target precedes the sealed KV tail";
pub(crate) const ERR_SEALED_PAGED: &str = "sealed KV is unavailable in paged pools";
pub(crate) const ERR_SEALED_VERIFY: &str = "sealed KV verification supports at most 16 rows";
pub(crate) const SEALED_VERIFY_MAX_ROWS: usize = TAIL_ROWS - SEAL_ROWS;
const _: () = assert!(SEALED_VERIFY_MAX_ROWS == 16);

/// One RNE 16-bit sink and tail store surrounding append-only sealed SoA planes.
#[derive(Clone, Debug)]
pub struct SealedPlane {
    pub(crate) sinks: Array,
    pub(crate) qs: Array,
    pub(crate) meta: Array,
    pub(crate) blk_mean: Array,
    pub(crate) tail: Array,
    pub(crate) sealed_len: usize,
    pub(crate) tail_len: usize,
    pub(crate) width: CodeWidth,
    pub(crate) fresh: Option<Array>,
    pub(crate) rotary_half: Option<usize>,
}

impl SealedPlane {
    pub(in crate::kvcache) fn arrays(&self) -> [&Array; 5] {
        [
            &self.sinks,
            &self.qs,
            &self.meta,
            &self.blk_mean,
            &self.tail,
        ]
    }

    pub(crate) fn verify_prefix(&self, len: usize) -> Result<()> {
        let suffix = len.saturating_sub(SINK_ROWS);
        if suffix < self.sealed_len && len != 0 {
            return Err(Error::Unsupported(ERR_SEALED_REWIND.into()));
        }
        if suffix > self.sealed_len + self.tail_len {
            return Err(Error::Internal(
                "sealed KV is shorter than the requested prefix".into(),
            ));
        }
        Ok(())
    }

    fn empty(x: &Array, width: CodeWidth) -> Result<Self> {
        Self::empty_packed(x, width, x.shape()[3])
    }

    fn empty_packed(x: &Array, width: CodeWidth, packed: usize) -> Result<Self> {
        let d = x.shape()[3];
        Ok(Self {
            sinks: zeros(x, x.dtype(), SINK_ROWS, d)?,
            qs: zeros(x, Dtype::U32, SEAL_ROWS, packed * width as usize / 32)?,
            meta: zeros(x, Dtype::F16, SEAL_ROWS, packed / BLOCK)?,
            blk_mean: zeros(x, Dtype::F16, 1, packed)?,
            tail: zeros(x, x.dtype(), TAIL_ROWS, d)?,
            sealed_len: 0,
            tail_len: 0,
            width,
            fresh: None,
            rotary_half: None,
        })
    }

    fn append(&self, cache: &KvCache, x: &Array, layer: u32, is_v: bool) -> Result<Self> {
        let (mut next, seal) = self.append_pending(cache, x)?;
        if let Some((live, rows)) = seal {
            next.seal_prefix(cache, &live, rows, layer, is_v)?;
        }
        Ok(next)
    }

    fn append_pending(&self, cache: &KvCache, x: &Array) -> Result<(Self, Option<(Array, usize)>)> {
        let mut next = self.clone();
        next.fresh = None;
        let offset = cache.len();
        self.verify_prefix(offset)?;
        let take_sinks = x.shape()[2].min(SINK_ROWS.saturating_sub(offset));
        if take_sinks > 0 {
            next.sinks =
                Array::try_write_slice(&self.sinks, &x.try_slice(2, 0, take_sinks)?, 2, offset)?;
        }
        if take_sinks == x.shape()[2] {
            return Ok((next, None));
        }
        let incoming = x.try_slice(2, take_sinks, x.shape()[2])?;
        let kept_tail = offset.saturating_sub(SINK_ROWS + self.sealed_len);
        let total = kept_tail + incoming.shape()[2];
        if cache.in_spec_verify {
            if total > TAIL_ROWS {
                return Err(Error::Unsupported(ERR_SEALED_VERIFY.into()));
            }
            next.tail = Array::try_write_slice(&self.tail, &incoming, 2, kept_tail)?;
            next.tail_len = total;
            return Ok((next, None));
        }
        let to_seal = total / SEAL_ROWS * SEAL_ROWS;
        if to_seal == 0 {
            next.tail = Array::try_write_slice(&self.tail, &incoming, 2, kept_tail)?;
        } else {
            let live = if kept_tail == 0 {
                incoming
            } else {
                Array::try_concatenate(&[&self.tail.try_slice(2, 0, kept_tail)?, &incoming], 2)?
            };
            if offset + 1 < SINK_ROWS + self.sealed_len + to_seal {
                next.fresh = Some(live.try_slice(2, 0, to_seal)?.try_contiguous()?);
            }
            return Ok((next, Some((live, to_seal))));
        }
        next.tail_len = total - to_seal;
        Ok((next, None))
    }

    fn seal_prefix(
        &mut self,
        cache: &KvCache,
        live: &Array,
        rows: usize,
        layer: u32,
        is_v: bool,
    ) -> Result<()> {
        let packed = ops::seal_64(&live.try_slice(2, 0, rows)?, layer, is_v, self.width)?;
        self.install_seal(cache, rows, packed)?;
        self.finish_seal(live, rows)
    }

    fn install_seal(&mut self, cache: &KvCache, rows: usize, (qs, meta, means): (Array, Array, Array)) -> Result<()> {
        let end = self.sealed_len + rows;
        let cap = cache
            .config()
            .rows_at(end.max(cache.reserve.saturating_sub(SINK_ROWS)));
        self.qs = append_rows(&self.qs, &qs, self.sealed_len, cap)?;
        self.meta = append_rows(&self.meta, &meta, self.sealed_len, cap)?;
        self.blk_mean = append_rows(
            &self.blk_mean,
            &means,
            self.sealed_len / SEAL_ROWS,
            cap / SEAL_ROWS,
        )?;
        self.sealed_len = end;
        Ok(())
    }

    fn finish_seal(&mut self, live: &Array, rows: usize) -> Result<()> {
        let tail = zeros(live, live.dtype(), TAIL_ROWS, live.shape()[3])?;
        let total = live.shape()[2];
        self.tail = if rows == total {
            tail
        } else {
            Array::try_write_slice(&tail, &live.try_slice(2, rows, total)?, 2, 0)?
        };
        self.tail_len = total - rows;
        Ok(())
    }
}

fn zeros(like: &Array, dtype: Dtype, rows: usize, width: usize) -> Result<Array> {
    let scalar = if dtype == Dtype::U32 {
        Array::from_indices(&[0], &[1], like.device())?
    } else {
        Array::scalar(0.0, like.device())?.try_astype(dtype)?
    };
    scalar
        .try_broadcast_to(&[1, like.shape()[1], rows, width])?
        .try_contiguous()
}

fn append_rows(old: &Array, new: &Array, start: usize, cap: usize) -> Result<Array> {
    let end = start + new.shape()[2];
    if end <= old.shape()[2] {
        return Array::try_write_slice(&old.try_contiguous()?, new, 2, start);
    }
    let mut parts = Vec::with_capacity(3);
    // Keep the old backing reachable until growth completes, even when the
    // first seal used none of its rows. Rollback holds only a weak handle.
    parts.push(old.try_slice(2, 0, start)?);
    parts.push(new.clone());
    if cap > end {
        parts.push(zeros(new, new.dtype(), cap - end, new.shape()[3])?);
    }
    Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 2)
}

pub(crate) fn append(
    cache: &KvCache,
    i: usize,
    mode: KvQuant,
    k: &Array,
    v: &Array,
) -> Result<KvLayer> {
    if cache.poisoned {
        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
    }
    let (kw, vw) = mode
        .sealed_widths()
        .ok_or_else(|| Error::Internal("expected sealed KV profile".into()))?;
    let layer = u32_of(i, "kv_source_layer")?;
    if k.shape() != v.shape() || k.device() != v.device() || k.dtype() != v.dtype() {
        return Err(Error::InvalidArgument(
            "sealed KV expects matching K/V inputs".into(),
        ));
    }
    let &[1, heads, rows, d] = k.shape() else {
        return Err(Error::InvalidArgument(
            "sealed KV requires [1, Hkv, T, D] inputs".into(),
        ));
    };
    let need = cache
        .len()
        .checked_add(rows)
        .ok_or_else(|| Error::Unsupported("sealed KV context overflow".into()))?;
    u32_of(need, "context")?;
    reference::tq4::check_head_dim(d).map_err(Error::Unsupported)?;
    if heads == 0 || heads >= 65_536 || rows == 0 {
        return Err(Error::InvalidArgument("sealed KV requires 1..=65535 heads and at least one row".into()));
    }
    if cache.in_spec_verify && rows > SEALED_VERIFY_MAX_ROWS {
        return Err(Error::Unsupported(ERR_SEALED_VERIFY.into()));
    }
    let old = cache.layers[i].as_ref();
    let write = |x: &Array, old: Option<&KvPlane>, width, is_v| {
        let x = cache.store_rows(x)?;
        let current = match old {
            Some(KvPlane::Sealed(p)) if p.rotary_half.is_none() => p.clone(),
            Some(KvPlane::Sealed(_)) => {
                return Err(Error::Unsupported("shared-plane sealed KV requires Fast Gemma 4 attention".into()));
            }
            None if cache.is_empty() => SealedPlane::empty(&x, width)?,
            _ => {
                return Err(Error::Internal(
                    "sealed KV layer has an incompatible backing store".into(),
                ));
            }
        };
        Ok(KvPlane::Sealed(current.append(cache, &x, layer, is_v)?))
    };
    Ok((
        write(k, old.map(|(k, _)| k), kw, false)?,
        write(v, old.map(|(_, v)| v), vw, true)?,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Attention {
    pub(crate) scale: u32,
    pub(crate) layer: u32,
    pub(crate) offset: u32,
    pub(crate) sealed: u32,
    pub(crate) fresh_start: u32,
    pub(crate) k_width: CodeWidth,
    pub(crate) v_width: CodeWidth,
    pub(crate) relative: bool,
    pub(crate) gated: bool,
    pub(crate) fast: bool,
    pub(crate) rotary_half_plus_one: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    q: &Array,
    k: &SealedPlane,
    v: &SealedPlane,
    layer: u32,
    offset: usize,
    scale: f32,
    fast: bool,
    relative: Option<&Array>,
) -> Result<Array> {
    attend_with_extra(q, k, v, layer, offset, scale, fast, relative, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_gated(
    q: &Array,
    k: &SealedPlane,
    v: &SealedPlane,
    layer: u32,
    offset: usize,
    scale: f32,
    gate: &Array,
) -> Result<Array> {
    let h = q.shape()[1];
    let d = q.shape()[3];
    let gate = gate
        .try_astype(Dtype::F32)?
        .try_reshape(&[1, 1, h, d])?
        .try_transpose(&[0, 2, 1, 3])?;
    attend_with_extra(q, k, v, layer, offset, scale, true, None, Some(&gate))?.try_reshape(&[
        1,
        1,
        h * d,
    ])
}

#[allow(clippy::too_many_arguments)]
fn attend_with_extra(
    q: &Array,
    k: &SealedPlane,
    v: &SealedPlane,
    layer: u32,
    offset: usize,
    scale: f32,
    fast: bool,
    relative: Option<&Array>,
    gate: Option<&Array>,
) -> Result<Array> {
    attend_impl(q, k, v, layer, offset, scale, fast, relative, gate, None)
}

#[allow(clippy::too_many_arguments)]
fn attend_impl(
    q: &Array, k: &SealedPlane, v: &SealedPlane, layer: u32, offset: usize, scale: f32,
    fast: bool, relative: Option<&Array>, gate: Option<&Array>, key_weight: Option<&Array>,
) -> Result<Array> {
    let &[1, h, tq, d] = q.shape() else {
        return Err(Error::InvalidArgument(
            "sealed KV attention requires [1, H, T, D] queries".into(),
        ));
    };
    let hkv = k.sinks.shape()[1];
    let end = offset
        .checked_add(tq)
        .ok_or_else(|| Error::Unsupported("sealed KV context overflow".into()))?;
    u32_of(end, "context")?;
    if fast {
        crate::eval::fast_attn::check_t1_logical_endpoint(end as u64)?;
    }
    if h == 0
        || !h.is_multiple_of(hkv)
        || tq == 0
        || d != k.sinks.shape()[3]
        || k.sealed_len != v.sealed_len
        || k.tail_len != v.tail_len
        || k.rotary_half != v.rotary_half
        || key_weight.is_some_and(|w| w.size() != d || w.device() != q.device())
        || q.device() != k.sinks.device()
        || !q.dtype().is_float()
    {
        return Err(Error::InvalidArgument(
            "sealed KV attention shape or dtype mismatch".into(),
        ));
    }
    k.verify_prefix(end)?;
    let rotary_half_plus_one = match (k.rotary_half, key_weight) {
        (None, None) => 0,
        (Some(half), Some(_)) if fast => u32_of(half / BLOCK + 1, "shared rotary half extent")?,
        _ => return Err(Error::Unsupported("shared-plane sealed KV requires Fast Gemma 4 attention".into())),
    };
    let mut inputs = vec![q.try_contiguous()?];
    for p in k.arrays().into_iter().chain(v.arrays()) {
        inputs.push(p.try_contiguous()?);
    }
    if let Some(rel) = relative
        && (rel.ndim() != 4
            || rel.shape()[..3] != [1, h, tq]
            || rel.shape()[3] == 0
            || rel.device() != q.device()
            || rel.dtype() != Dtype::F32)
    {
        return Err(Error::InvalidArgument(
            "sealed KV relative score table mismatch".into(),
        ));
    }
    inputs.push(relative.or(gate).unwrap_or(q).try_contiguous()?);
    let mut fresh_start = 0;
    if let (Some(kf), Some(vf)) = (&k.fresh, &v.fresh) {
        fresh_start = u32_of(
            SINK_ROWS + k.sealed_len - kf.shape()[2],
            "fresh sealed block start",
        )?;
        inputs.extend([kf.clone(), vf.clone()]);
    }
    if let Some(weight) = key_weight {
        inputs.push(weight.try_astype(Dtype::F32)?.try_contiguous()?);
    }
    let params = Attention {
        scale: scale.to_bits(),
        layer,
        offset: u32_of(offset, "context")?,
        sealed: u32_of(k.sealed_len, "sealed rows")?,
        fresh_start,
        k_width: k.width,
        v_width: v.width,
        relative: relative.is_some(),
        gated: gate.is_some(),
        fast,
        rotary_half_plus_one,
    };
    Array::op(
        Prim::KvSealedAttention(params),
        q.dtype(),
        q.shape().to_vec(),
        q.device(),
        inputs,
    )
}

pub(in crate::kvcache) fn discard_fresh_views(layers: &mut [Option<KvLayer>]) {
    for (k, v) in layers.iter_mut().flatten() {
        if let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (k, v) {
            k.fresh = None;
            v.fresh = None;
        }
    }
}

impl super::super::checkpoint::KvSharedPrefix {
    pub(in crate::kvcache) fn verify_prefix_layers(&self, cache: &KvCache, len: usize) -> Result<()> {
        for (i, (k, v)) in self.layers.iter().enumerate().filter_map(|(i, p)| Some((i, p.as_ref()?))) {
            let rows = len.min(cache.layer_max_rows(i));
            k.verify_rows(rows)?;
            v.verify_rows(rows)?;
        }
        Ok(())
    }
}

pub(in crate::kvcache) fn slice_shared_planes(layers: &mut [Option<KvLayer>], len: usize) -> Result<()> {
    for (k, v) in layers.iter_mut().flatten() {
        if let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (k, v) {
            for p in [k, v] {
                p.verify_prefix(len)?;
                p.rewind_tail(len);
            }
        }
    }
    Ok(())
}

impl SealedPlane {
    fn logical_tail_len(&self, len: usize) -> usize {
        len.saturating_sub(SINK_ROWS + self.sealed_len)
    }

    fn rewind_tail(&mut self, len: usize) {
        self.tail_len = self.logical_tail_len(len);
    }
}

struct SealedVerifyGuard<'a> {
    cache: &'a mut KvCache,
    prev: bool,
}

impl Drop for SealedVerifyGuard<'_> {
    fn drop(&mut self) {
        if self.prev {
            self.cache.in_spec_verify = true;
        } else {
            self.cache.exit_sealed_verify();
        }
    }
}

struct SealedVerifyBatchGuard<'a, 'b> {
    caches: &'a mut [&'b mut KvCache],
    prev: Vec<bool>,
}

impl Drop for SealedVerifyBatchGuard<'_, '_> {
    fn drop(&mut self) {
        for (cache, prev) in self.caches.iter_mut().zip(self.prev.iter().copied()) {
            if prev {
                cache.in_spec_verify = true;
            } else {
                cache.exit_sealed_verify();
            }
        }
    }
}

impl KvCache {
    pub(crate) fn is_sealed(&self) -> bool {
        self.config().quant.is_some_and(KvQuant::is_sealed)
    }

    /// Maximum draft tokens per speculative verification pass (`1 + draft_len <= 16` rows) for
    /// sealed caches; `None` when the cache is unsealed.
    pub(crate) fn max_sealed_verify_draft(&self) -> Option<usize> {
        self.is_sealed().then_some(SEALED_VERIFY_MAX_ROWS - 1)
    }

    /// Validate `rows <= 16`, normalize any committed `>= 64`-row tail block before draft rows are
    /// appended, and arm `in_spec_verify = true`. Returns `true` when sealed-verify mode was armed.
    pub(crate) fn enter_sealed_verify(&mut self, rows: usize) -> Result<bool> {
        if !self.is_sealed() {
            return Ok(false);
        }
        if rows > SEALED_VERIFY_MAX_ROWS {
            return Err(Error::Unsupported(ERR_SEALED_VERIFY.into()));
        }
        // Normalize committed blocks before any draft rows are visible to the cache.
        let replacements = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, layer)| match layer {
                Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) if k.logical_tail_len(self.len) >= SEAL_ROWS => {
                    Some((i, k, v))
                }
                _ => None,
            })
            .map(|(i, k, v)| -> Result<_> {
                let (mut k, mut v) = (k.clone(), v.clone());
                let layer = u32_of(i, "kv_source_layer")?;
                let kt = k.tail.try_slice(2, 0, k.logical_tail_len(self.len))?;
                let vt = v.tail.try_slice(2, 0, v.logical_tail_len(self.len))?;
                if let Some(half) = k.rotary_half {
                    keqv::seal_pair(self, (&mut k, &mut v), (&kt, &vt), SEAL_ROWS, layer, half)?;
                } else {
                    k.seal_prefix(self, &kt, SEAL_ROWS, layer, false)?;
                    v.seal_prefix(self, &vt, SEAL_ROWS, layer, true)?;
                }
                Ok((i, (KvPlane::Sealed(k), KvPlane::Sealed(v))))
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, pair) in replacements {
            self.layers[i] = Some(pair);
        }
        self.in_spec_verify = true;
        Ok(true)
    }

    pub(crate) fn exit_sealed_verify(&mut self) {
        self.in_spec_verify = false;
    }

    pub(crate) fn with_sealed_verify<T>(
        &mut self,
        rows: usize,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let prev = self.in_spec_verify;
        let guard = SealedVerifyGuard { cache: self, prev };
        guard.cache.enter_sealed_verify(rows)?;
        run(guard.cache)
    }

    /// Arm sealed-verify mode on every cache whose `verify_rows[i] > 0`, normalizing any committed
    /// `>= 64`-token tail blocks first, and unconditionally restore `in_spec_verify` on all caches
    /// when `run` returns, errors, or unwinds.
    pub(crate) fn try_with_sealed_verify_batch<T>(
        caches: &mut [&mut KvCache],
        verify_rows: &[usize],
        run: impl FnOnce(&mut [&mut KvCache]) -> Result<T>,
    ) -> Result<T> {
        if caches.len() != verify_rows.len() {
            return Err(Error::InvalidArgument(format!(
                "sealed KV verify batch length mismatch ({}, {})",
                caches.len(),
                verify_rows.len()
            )));
        }
        if !caches.iter().any(|c| c.is_sealed()) {
            return run(caches);
        }
        for (cache, &rows) in caches.iter().zip(verify_rows) {
            if rows > SEALED_VERIFY_MAX_ROWS && cache.is_sealed() {
                return Err(Error::Unsupported(ERR_SEALED_VERIFY.into()));
            }
        }
        let prev: Vec<bool> = caches.iter().map(|c| c.in_spec_verify).collect();
        let guard = SealedVerifyBatchGuard { caches, prev };
        for (cache, &rows) in guard.caches.iter_mut().zip(verify_rows) {
            if rows > 0 {
                cache.enter_sealed_verify(rows)?;
            }
        }
        run(guard.caches)
    }

    pub(in crate::kvcache) fn rewind_sealed_planes(&mut self, keep: usize) {
        if keep == 0 { self.invalidate_dyadic(); } else if keep < self.len { self.reset_dyadic_routes(); }
        for (k, v) in self.layers.iter_mut().flatten() {
            if let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (k, v) {
                k.rewind_tail(keep);
                v.rewind_tail(keep);
            }
        }
    }
}

pub(in crate::kvcache) fn estimate(
    m: &KvDims,
    prompt: usize,
    context: usize,
    reserve: usize,
    cfg: &KvCacheConfig,
    usage: KvUse,
    widths: [reference::tq4::CodeWidth; 2],
) -> KvEstimate {
    use reference::tq4::{BLOCK, SEAL_ROWS, SINK_ROWS, TAIL_ROWS};
    let capacity = |len: usize| {
        let filled = len.saturating_sub(SINK_ROWS) / SEAL_ROWS * SEAL_ROWS;
        if filled == 0 {
            SEAL_ROWS
        } else {
            cfg.rows_at(filled.max(reserve.saturating_sub(SINK_ROWS)))
        }
    };
    let rows = capacity(context);
    let chunk = cfg.chunk().unwrap_or(context);
    let first = capacity(prompt.min(chunk));
    let heads = m.kv_heads;
    let layer_rows =
        |n: usize, d: usize| crate::alloc::bucket(heads.saturating_mul(n).saturating_mul(d));
    let width = m.head_dim;
    let dense_row = width.saturating_mul(2);
    let sinks = layer_rows(SINK_ROWS, dense_row);
    let tail = layer_rows(TAIL_ROWS, dense_row);
    let packed = |rows| {
        widths.into_iter().fold(0usize, |sum, bits| {
            sum.saturating_add(layer_rows(rows, width * bits as usize / 8))
                .saturating_add(layer_rows(rows, width / BLOCK * 2))
                .saturating_add(layer_rows(rows / SEAL_ROWS, dense_row))
        })
    };
    let bytes = packed(rows)
        .saturating_add(2 * (sinks + tail))
        .saturating_mul(m.layers);
    let growth_bytes = if first < rows {
        packed(crate::kvcache::estimate::rows_before_growth(rows)).saturating_mul(m.layers)
    } else {
        0
    };
    let checkpoint_bytes = if usage == KvUse::MultiTurn && chunk < context {
        2usize.saturating_mul(sinks + tail).saturating_mul(m.layers)
    } else {
        0
    };
    let transient_bytes = 2usize
        .saturating_mul(layer_rows(
            chunk.min(context).saturating_add(TAIL_ROWS),
            dense_row,
        ))
        .saturating_mul(m.layers);
    let (k, v) = cfg.kv_row_bytes(width, m.dt);
    let bytes_per_token = (k + v).saturating_mul(heads).saturating_mul(m.layers);
    let peak_bytes = bytes
        .saturating_add(growth_bytes)
        .saturating_add(checkpoint_bytes)
        .saturating_add(transient_bytes);
    KvEstimate {
        bytes_per_token,
        rows,
        bytes,
        growth_bytes,
        checkpoint_bytes,
        transient_bytes,
        attention_scratch_bytes: 0,
        peak_bytes,
    }
}
