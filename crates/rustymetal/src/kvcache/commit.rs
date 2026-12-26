//! Committing a forward call's new stores into the cache (plain, speculative, Qwen4, Inkling2)
//! and the graph-construction undo snapshot. Split from `kvcache.rs`.

use super::{KvCache, KvGraphUndo, KvPlane, NewKv, NewLinear, checkpoint};
use crate::alloc::Storage;
use crate::array::{Array, Prim};
use crate::{Device, Dtype, Error, Result};
use std::sync::{Arc, Weak};

/// Weak handle to an evaluated buffer before a chunk (used by `checkpoint.rs` rollback).
#[derive(Clone)]
pub(super) struct Pre {
    buf: Weak<Storage>,
    dtype: Dtype,
    shape: Vec<usize>,
    strides: Vec<isize>,
    offset: usize,
    device: Device,
}

impl Pre {
    pub(super) fn of(a: &Array) -> Option<Pre> {
        let buf = Arc::downgrade(&a.storage()?);
        Some(Pre { buf, dtype: a.dtype(), shape: a.shape().to_vec(), strides: a.strides().to_vec(), offset: a.offset(), device: a.device() })
    }

    pub(super) fn get(&self) -> Option<Array> {
        Array::from_storage_view(self.buf.upgrade()?, self.dtype, self.shape.clone(), self.strides.clone(), self.offset, self.device).ok()
    }
}

#[derive(Clone)]
pub(super) enum PrePlane {
    Single(Pre),
    Tq4 { qs: Pre, meta: Pre },
    Sealed(Box<[Pre; 4]>),
}

impl PrePlane {
    pub(super) fn of(p: &KvPlane) -> Option<Self> {
        match p {
            KvPlane::Single(a) => Some(Self::Single(Pre::of(a)?)),
            KvPlane::Tq4 { qs, meta } => Some(Self::Tq4 { qs: Pre::of(qs)?, meta: Pre::of(meta)? }),
            KvPlane::Sealed(p) => {
                let [sinks, qs, meta, mean, _] = p.arrays();
                Some(Self::Sealed(Box::new([Pre::of(sinks)?, Pre::of(qs)?, Pre::of(meta)?, Pre::of(mean)?])))
            }
        }
    }
}

pub(super) fn evaluated_plane_base(cur: &KvPlane, pre: Option<PrePlane>) -> Option<KvPlane> {
    match (cur, pre) {
        (KvPlane::Single(a), Some(PrePlane::Single(p))) => Some(KvPlane::Single(evaluated_base(a, Some(p))?)),
        (KvPlane::Single(a), None) => Some(KvPlane::Single(evaluated_base(a, None)?)),
        (KvPlane::Tq4 { qs, meta }, Some(PrePlane::Tq4 { qs: pq, meta: pm })) => Some(KvPlane::Tq4 {
            qs: evaluated_base(qs, Some(pq))?,
            meta: evaluated_base(meta, Some(pm))?,
        }),
        (KvPlane::Tq4 { qs, meta }, None) => Some(KvPlane::Tq4 {
            qs: evaluated_base(qs, None)?,
            meta: evaluated_base(meta, None)?,
        }),
        (KvPlane::Sealed(p), pre) => {
            let pre = match pre {
                Some(PrePlane::Sealed(parts)) => parts.map(Some),
                None => std::array::from_fn(|_| None),
                _ => return None,
            };
            let [sinks, qs, meta, blk_mean, _] = p.arrays();
            Some(KvPlane::Sealed(super::tq4::sealed::SealedPlane {
                sinks: evaluated_base(sinks, pre[0].clone())?,
                qs: evaluated_base(qs, pre[1].clone())?,
                meta: evaluated_base(meta, pre[2].clone())?,
                blk_mean: evaluated_base(blk_mean, pre[3].clone())?,
                tail: p.tail.clone(),
                ..p.clone()
            }))
        }
        _ => None,
    }
}

pub(super) fn evaluated_base(cur: &Array, pre: Option<Pre>) -> Option<Array> {
    let mut x = cur.clone();
    loop {
        if x.is_evaluated() {
            return Some(x);
        }
        match x.pending() {
            Some((Prim::WriteSlice { .. }, ins)) => x = ins[0].clone(),
            _ => break,
        }
    }
    pre?.get()
}

/// Only mutable 16-bit backing needs a strong snapshot, independent of sealed history length.
pub(super) struct SealedSnapshot {
    sinks: Option<Array>,
    tail: Array,
    sealed_len: usize,
    tail_len: usize,
}

impl SealedSnapshot {
    fn new(p: &super::tq4::sealed::SealedPlane, len: usize) -> Result<Self> {
        let tail = p.tail.try_copy()?;
        let sinks = (len < reference::tq4::SINK_ROWS).then(|| p.sinks.try_copy()).transpose()?;
        let mut roots = vec![&tail];
        roots.extend(sinks.iter());
        crate::eval(&roots)?;
        Ok(Self { sinks, tail, sealed_len: p.sealed_len, tail_len: p.tail_len })
    }

    fn restore(snapshot: Option<Self>, base: Option<KvPlane>) -> Option<KvPlane> {
        match (snapshot, base) {
            (Some(s), Some(KvPlane::Sealed(mut p))) => {
                if let Some(sinks) = s.sinks {
                    p.sinks = sinks;
                }
                p.tail = s.tail;
                p.sealed_len = s.sealed_len;
                p.tail_len = s.tail_len;
                Some(KvPlane::Sealed(p))
            }
            (None, base) => base,
            _ => None,
        }
    }
}

pub(super) fn restore_sealed_pair(
    (sk, sv): (Option<SealedSnapshot>, Option<SealedSnapshot>),
    (k, v): (Option<KvPlane>, Option<KvPlane>),
) -> Result<(KvPlane, KvPlane)> {
    let fail = || crate::Error::Internal("no evaluated KV store to roll back to".into());
    let mut k = SealedSnapshot::restore(sk, k).ok_or_else(fail)?;
    let mut v = SealedSnapshot::restore(sv, v).ok_or_else(fail)?;
    if let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = (&mut k, &mut v) {
        use reference::tq4::SEAL_ROWS;
        let cap = [k.qs.shape()[2], v.qs.shape()[2], k.meta.shape()[2], v.meta.shape()[2],
            k.blk_mean.shape()[2] * SEAL_ROWS, v.blk_mean.shape()[2] * SEAL_ROWS]
            .into_iter().min().ok_or_else(fail)?;
        if cap < k.sealed_len || cap < v.sealed_len {
            return Err(fail());
        }
        let crop = |a: &mut Array, rows| -> Result<()> {
            if a.shape()[2] != rows {
                let storage = a.storage().ok_or_else(fail)?;
                let mut shape = a.shape().to_vec();
                shape[2] = rows;
                *a = Array::from_storage_view(storage, a.dtype(), shape, a.strides().to_vec(), a.offset(), a.device())?;
            }
            Ok(())
        };
        for p in [k, v] {
            crop(&mut p.qs, cap)?;
            crop(&mut p.meta, cap)?;
            crop(&mut p.blk_mean, cap / SEAL_ROWS)?;
        }
    }
    Ok((k, v))
}

pub(super) type SealedSnapshots = Vec<Option<(SealedSnapshot, SealedSnapshot)>>;

impl KvCache {
    pub(super) fn checkpoint_sealed_planes(&self) -> Result<SealedSnapshots> {
        if !self.config().quant.is_some_and(super::KvQuant::is_sealed) {
            return Ok(Vec::new());
        }
        self.layers.iter().map(|layer| match layer {
            Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) =>
                Ok(Some((SealedSnapshot::new(k, self.len)?, SealedSnapshot::new(v, self.len)?))),
            _ => Ok(None),
        }).collect()
    }
}

fn single_layers(new: Vec<Option<(Array, Array)>>) -> NewKv {
    new.into_iter().map(|l| l.map(|(k, v)| (KvPlane::Single(k), KvPlane::Single(v)))).collect()
}

impl KvCache {
    pub(crate) fn new_draft_ring(rows: u32) -> Self {
        let mut cache = Self::new(1, super::KvCacheConfig {
            store_dtype: Some(crate::Dtype::BF16),
            ..Default::default()
        });
        cache.layer_layouts[0] = super::LayerLayout::SwaRing { window: rows, ring: rows };
        cache.reserve(rows as usize);
        cache
    }

    pub(crate) fn attend_draft_ring(&self, q: &Array, k: &Array, v: &Array, scale: f32) -> Result<(Array, super::KvLayer)> {
        self.attend_window_mode(0, q, k, v, scale, self.slot_layout(0).window, crate::AttnImpl::Exact, false)
    }

    pub(crate) fn commit(&mut self, new: NewKv, linear: NewLinear, t: usize) {
        self.commit_spec(new, linear, t, Vec::new());
    }

    pub(crate) fn commit_spec(
        &mut self,
        mut new: NewKv,
        linear: NewLinear,
        t: usize,
        spec_lin: Vec<NewLinear>,
    ) {
        self.invalidate_logical_views();
        let base_len = self.len;
        super::tq4::sealed::discard_fresh_views(&mut new);
        self.layers = new;
        self.linear = linear;
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: Vec::new(),
            })
        } else {
            None
        };
        self.len += t;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_qwen4(
        &mut self,
        new: Vec<Option<(Array, Array)>>,
        linear: NewLinear,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        ple_conv: Vec<Option<Array>>,
        tokens: &[u32],
        ngram_hist: usize,
        spec_lin: Vec<NewLinear>,
        spec_ple: Vec<Vec<Option<Array>>>,
    ) {
        let base_len = self.len;
        let mut spec_prev_toks = Vec::new();
        if !spec_lin.is_empty() {
            spec_prev_toks.reserve(spec_lin.len());
            for p in 1..=spec_lin.len() {
                if ngram_hist > 0 {
                    let mut v = Vec::with_capacity(self.qwen4_prev_tokens.len() + p);
                    v.extend_from_slice(&self.qwen4_prev_tokens);
                    v.extend_from_slice(&tokens[..p]);
                    if v.len() > ngram_hist {
                        v.drain(..v.len() - ngram_hist);
                    }
                    spec_prev_toks.push(v);
                } else {
                    spec_prev_toks.push(Vec::new());
                }
            }
        }
        self.invalidate_logical_views();
        self.layers = single_layers(new);
        self.linear = linear;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.qwen4_ple_conv = ple_conv;
        if ngram_hist > 0 {
            self.qwen4_prev_tokens.extend_from_slice(tokens);
            if self.qwen4_prev_tokens.len() > ngram_hist {
                let drop_n = self.qwen4_prev_tokens.len() - ngram_hist;
                self.qwen4_prev_tokens.drain(..drop_n);
            }
        }
        self.spec_steps = if !spec_lin.is_empty() {
            Some(checkpoint::KvSpecSteps {
                base_len,
                linear: spec_lin,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: spec_ple,
                qwen4_prev_tokens: spec_prev_toks,
                inkling2_conv: Vec::new(),
            })
        } else {
            None
        };
        self.len += tokens.len();
    }

    pub(crate) fn set_spec_lazy_keep(&mut self, keep: Vec<Array>) {
        if let Some(sp) = self.spec_steps.as_mut() {
            sp.lazy_keep = keep;
        }
    }

    pub(crate) fn commit_inkling2(&mut self, mut new: NewKv, conv: Vec<Option<Array>>, t: usize) {
        self.invalidate_logical_views();
        super::tq4::sealed::discard_fresh_views(&mut new);
        self.layers = new;
        self.inkling2_conv = conv;
        self.spec_steps = None;
        self.len += t;
    }

    pub(crate) fn commit_inkling2_speculative(
        &mut self, kv: NewKv, histories: Vec<Option<Array>>, t: usize, history: usize,
    ) -> Result<()> {
        let mut windows = Vec::with_capacity(t + 1);
        for boundary in 0..=t {
            windows.push(histories.iter().map(|slot| {
                let rows = slot.as_ref().ok_or_else(|| {
                    Error::Internal("missing Inkling 2 speculative shortconv history".into())
                })?;
                rows.try_slice(1, boundary, boundary + history).map(Some)
            }).collect::<Result<Vec<_>>>()?);
        }
        let live = windows[t].iter().map(|a| a.as_ref().map(Array::try_copy).transpose()).collect::<Result<_>>()?;
        let base_len = self.len;
        self.commit_inkling2(kv, live, t);
        self.spec_steps = Some(checkpoint::KvSpecSteps {
            base_len,
            linear: Vec::new(),
            lazy_keep: histories.into_iter().flatten().collect(),
            qwen4_ple_conv: Vec::new(),
            qwen4_prev_tokens: Vec::new(),
            inkling2_conv: windows,
        });
        Ok(())
    }

    /// Lightweight pre-graph-construction snapshot so a lazy `forward` / `forward_tapped` whose
    /// `logits_from_hidden` fails after `hidden` committed can restore `self` before returning `Err`.
    /// Dropped before `forward` returns `Ok`, so no extra `Arc` reference survives into `eval`.
    pub(crate) fn graph_undo(&self) -> KvGraphUndo {
        KvGraphUndo {
            layers: self.layers.clone(),
            shared_trunk: self.shared_trunk.clone(),
            trunk_len: self.trunk_len,
            linear: self.linear.clone(),
            qwen4_idx_k: self.qwen4_idx_k.clone(),
            qwen4_idx_pool: self.qwen4_idx_pool.clone(),
            qwen4_ple_conv: self.qwen4_ple_conv.clone(),
            qwen4_prev_tokens: self.qwen4_prev_tokens.clone(),
            inkling2_conv: self.inkling2_conv.clone(),
            mla_kv: self.mla_kv.clone(),
            deepseek41: self.deepseek41.clone(),
            spec_steps: self.spec_steps.clone(),
            first_media_pos: self.first_media_pos,
            len: self.len,
        }
    }

    pub(crate) fn restore_graph_undo(&mut self, undo: KvGraphUndo) {
        self.clear_mla_sparse();
        self.invalidate_dyadic();
        self.invalidate_logical_views();
        self.layers = undo.layers;
        self.shared_trunk = undo.shared_trunk;
        self.trunk_len = undo.trunk_len;
        self.linear = undo.linear;
        self.qwen4_idx_k = undo.qwen4_idx_k;
        self.qwen4_idx_pool = undo.qwen4_idx_pool;
        self.qwen4_ple_conv = undo.qwen4_ple_conv;
        self.qwen4_prev_tokens = undo.qwen4_prev_tokens;
        self.inkling2_conv = undo.inkling2_conv;
        self.mla_kv = undo.mla_kv;
        self.deepseek41 = undo.deepseek41;
        self.spec_steps = undo.spec_steps;
        self.first_media_pos = undo.first_media_pos;
        self.len = undo.len;
        self.mm_trim();
    }
}
