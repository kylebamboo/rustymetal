//! Multi-sequence single-graph paged KV batch write transaction (`PagedBatchWriteTx`).

use super::super::pool_alloc::lock_alloc;
use super::super::{KvPlane, u32_of};
use super::{BlockAllocator, PagedKvPool, PagedSeq, PagedSeqView};
use super::irope::{IropeBatchState, IropeChunkSlot};
use super::paged_sealed::{self, seal_tx::{RawLayer, SealedPool}};
use super::swa::{SwaBatchState, SwaRingSlot};
use crate::linear::LinearState;
use crate::{Array, AttnImpl, Dtype, Error, ExecMode, Result};
use std::sync::{Arc, Mutex};

/// Per-slot `(q, k, v)` tensors (`[1, H, m_s, D]` / `[1, Hkv, m_s, D]`) passed to
/// [`PagedBatchWriteTx::write_and_attend_layer`].
#[derive(Copy, Clone)]
pub struct SlotQkv<'a> {
    pub q: &'a Array,
    pub k: &'a Array,
    pub v: &'a Array,
}

/// Per-(slot, layer) GPU LRU routing buffers passed into paged sealed attention when spilling is active.
pub(crate) struct PagedSpillRouteLayer {
    pub residency_bitmap: Array,
    pub lambda_per_layer: Array,
    pub kappa: usize,
    pub selected_out: Array,
    pub deferred_out: Array,
}

struct BatchSlotPlan {
    start_pos: usize,
    t: usize,
    first_blk: usize,
    need_blocks: usize,
    target_blocks: Vec<u32>,
    write_block_ids: Option<Array>,
}

/// Multi-sequence two-phase RAII write+attend transaction returned by
/// [`PagedKvPool::begin_batch_append`].
///
/// Reserves CoW and tail blocks for all `B` sequences atomically under one allocator lock,
/// chains per-layer writes linearly (`pool[l] -> copy_block* -> write(0) -> ... -> write(B-1)`),
/// binds attention strictly to the final post-write plane (`p_final`) using post-append
/// [`PagedSeqView`]s, and commits pool + sequences + CoW releases only after a single `eval`
/// in [`PagedBatchWriteTx::commit_with_roots`] succeeds. Dropping uncommitted frees only
/// newly allocated CoW and tail blocks.
pub struct PagedBatchWriteTx<'a> {
    pool: &'a mut PagedKvPool,
    seqs: Vec<&'a mut PagedSeq>,
    slots: Vec<BatchSlotPlan>,
    cow_new: Vec<(usize, usize, u32, u32)>,
    new_tail: Vec<u32>,
    pending_k: Vec<KvPlane>,
    pending_v: Vec<KvPlane>,
    pending_sealed: Option<SealedPool>,
    pending_raw: Vec<Vec<RawLayer>>,
    pending_linear: Vec<Option<Vec<Option<LinearState>>>>,
    staged_linear: Vec<Vec<bool>>,
    swa: SwaBatchState,
    irope: IropeBatchState,
    written_layers: Vec<bool>,
    committed: bool,
}

impl<'a> PagedBatchWriteTx<'a> {
    /// Read-only access to the underlying [`PagedKvPool`] during the transaction.
    pub fn pool(&self) -> &PagedKvPool { self.pool }
    /// Read-only access to `slot`'s committed pre-step recurrent state at `model_layer`.
    pub(crate) fn linear_state(&self, slot: usize, model_layer: usize) -> Option<&LinearState> {
        self.seqs.get(slot).and_then(|s| s.linear_state(model_layer))
    }
    /// Read-only access to `slot`'s committed pre-step SWA ring at `swa_idx` and `ring_end`.
    pub(crate) fn swa_slot(&self, slot: usize, swa_idx: usize) -> Option<(&SwaRingSlot, usize)> {
        let seq = self.seqs.get(slot)?;
        Some((seq.swa.as_ref()?.get(swa_idx)?, seq.swa_ring_end()))
    }
    /// Stage updated SWA ring buffers `(k, v)` for `(slot, swa_idx)` to commit atomically.
    pub(crate) fn set_swa_layer(&mut self, slot: usize, swa_idx: usize, k: Array, v: Array) -> Result<()> {
        self.swa.set_layer(slot, swa_idx, k, v)
    }
    /// Read-only access to `slot`'s committed pre-step iRoPE open chunk at `irope_idx`.
    pub(crate) fn irope_slot(&self, slot: usize, irope_idx: usize) -> Option<&IropeChunkSlot> {
        self.seqs.get(slot)?.irope.as_ref()?.get(irope_idx)
    }
    /// Stage updated iRoPE open chunk `(chunk_start, k, v)` for `(slot, irope_idx)`.
    pub(crate) fn set_irope_layer(&mut self, slot: usize, irope_idx: usize, chunk_start: usize, k: Option<Array>, v: Option<Array>) -> Result<()> {
        self.irope.set_layer(slot, irope_idx, chunk_start, k, v)
    }

    /// Stage an updated recurrent [`LinearState`] for `(slot, model_layer)` to commit atomically
    /// with [`Self::commit_with_roots`]. Leaves `seq.linear` untouched on rollback.
    pub(crate) fn set_linear_state(&mut self, slot: usize, model_layer: usize, state: LinearState) -> Result<()> {
        let lin = self
            .pending_linear
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: slot[{slot}] has no recurrent linear state")))?;
        let lin_len = lin.len();
        if !self.pool.geom.recurrent_layers.contains(&model_layer) {
            return Err(Error::InvalidArgument(format!(
                "PagedBatchWriteTx: model_layer {model_layer} is not a recurrent layer"
            )));
        }
        let dst = lin
            .get_mut(model_layer)
            .ok_or_else(|| Error::InvalidArgument(format!("PagedBatchWriteTx: model_layer {model_layer} out of bounds ({lin_len})")))?;
        *dst = Some(state);
        if let Some(flags) = self.staged_linear.get_mut(slot)
            && let Some(flag) = flags.get_mut(model_layer)
        {
            *flag = true;
        }
        Ok(())
    }

    /// Planned post-append physical block table for `slot`.
    pub fn target_blocks(&self, slot: usize) -> Option<&[u32]> { self.slots.get(slot).map(|s| s.target_blocks.as_slice()) }

    /// Post-append [`PagedSeqView`] for `slot` (visible to attention before commit).
    pub fn post_view(&self, slot: usize) -> Option<PagedSeqView<'_>> {
        self.slots.get(slot).map(|s| PagedSeqView { blocks: &s.target_blocks, len: s.start_pos + s.t })
    }

    /// Linearly write all `B` slots' `(k, v)` into `layer`'s pending pool planes, then attend
    /// strictly against `p_final` (batching `Tq == 1` slots, dispatching `Tq > 1` individually).
    pub fn write_and_attend_layer(
        &mut self, layer: usize, slot_qkv: &[SlotQkv<'_>], scale: f32, attn: AttnImpl, exec_mode: ExecMode,
    ) -> Result<Vec<Array>> {
        self.write_and_attend_pre_rope(layer, slot_qkv, None, scale, attn, exec_mode, None, None)
    }

    /// Dense paged write+attend preserving Exact masked future non-finite propagation on `m_s > 1`.
    pub(crate) fn write_and_attend_layer_exact_full_causal(
        &mut self, layer: usize, slot_qkv: &[SlotQkv<'_>], scale: f32, attn: AttnImpl, exec_mode: ExecMode,
    ) -> Result<Vec<Array>> {
        self.write_and_attend_inner(layer, slot_qkv, None, scale, attn, exec_mode, None, None, true)
    }

    /// Alias for Llama 4 dense multi-token Exact global gather (`Tq == 1`, `Flash`, `Fast` stay paged).
    pub(crate) fn write_and_attend_layer_exact_gather(
        &mut self, layer: usize, slot_qkv: &[SlotQkv<'_>], scale: f32, attn: AttnImpl, exec_mode: ExecMode,
    ) -> Result<Vec<Array>> {
        self.write_and_attend_inner(layer, slot_qkv, None, scale, attn, exec_mode, None, None, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_and_attend_pre_rope(
        &mut self, layer: usize, slot_qkv: &[SlotQkv<'_>], pre_rope: Option<&[(Array, Array)]>,
        scale: f32, attn: AttnImpl, exec_mode: ExecMode,
        bypass_sparse: Option<&[bool]>, spill_routes: Option<&[Vec<Option<PagedSpillRouteLayer>>]>,
    ) -> Result<Vec<Array>> {
        self.write_and_attend_inner(layer, slot_qkv, pre_rope, scale, attn, exec_mode, bypass_sparse, spill_routes, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_and_attend_inner(
        &mut self, layer: usize, slot_qkv: &[SlotQkv<'_>], pre_rope: Option<&[(Array, Array)]>,
        scale: f32, attn: AttnImpl, exec_mode: ExecMode,
        bypass_sparse: Option<&[bool]>, spill_routes: Option<&[Vec<Option<PagedSpillRouteLayer>>]>,
        exact_full_causal_prefill: bool,
    ) -> Result<Vec<Array>> {
        if layer >= self.pool.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.pool.layers)));
        }
        if self.written_layers[layer] {
            return Err(Error::InvalidArgument(format!("PagedBatchWriteTx: layer {layer} already written")));
        }
        let b = self.slots.len();
        if slot_qkv.len() != b {
            return Err(Error::InvalidArgument(format!(
                "PagedBatchWriteTx::write_and_attend_layer: slot_qkv len {} != batch {b}",
                slot_qkv.len()
            )));
        }
        // Validate all slots and target block writability before mutating pending planes.
        let mut expected_h: Option<usize> = None;
        let mut expected_q_dt: Option<Dtype> = None;
        for (s, (qkv, plan)) in slot_qkv.iter().zip(&self.slots).enumerate() {
            if plan.t == 0 {
                return Err(Error::InvalidArgument(format!(
                    "PagedBatchWriteTx::write_and_attend_layer: slot[{s}] has 0 tokens"
                )));
            }
            let &[qb, qh, qt, qd] = qkv.q.shape() else {
                return Err(Error::InvalidArgument(format!(
                    "write_and_attend_layer: slot[{s}] q {:?} not 4-D",
                    qkv.q.shape()
                )));
            };
            let &[kb, kh, kt, kd] = qkv.k.shape() else {
                return Err(Error::InvalidArgument(format!(
                    "write_and_attend_layer: slot[{s}] k {:?} not 4-D",
                    qkv.k.shape()
                )));
            };
            if qb != 1
                || qt != plan.t
                || qd != self.pool.head_dim
                || qh == 0
                || !qh.is_multiple_of(self.pool.hkv)
                || qkv.q.device() != self.pool.device
            {
                return Err(Error::InvalidArgument(format!(
                    "write_and_attend_layer: slot[{s}] q shape/device mismatch"
                )));
            }
            if kb != 1
                || kh != self.pool.hkv
                || kt != plan.t
                || kd != self.pool.head_dim
                || qkv.v.shape() != qkv.k.shape()
                || qkv.k.device() != self.pool.device
                || qkv.v.device() != self.pool.device
            {
                return Err(Error::InvalidArgument(format!(
                    "write_and_attend_layer: slot[{s}] k/v shape/device mismatch"
                )));
            }
            if let Some(eh) = expected_h
                && eh != qh
            {
                return Err(Error::InvalidArgument("write_and_attend_layer: mismatched query head counts".into()));
            }
            expected_h = Some(qh);
            if let Some(edt) = expected_q_dt
                && edt != qkv.q.dtype()
            {
                return Err(Error::InvalidArgument("write_and_attend_layer: mismatched query dtypes".into()));
            }
            expected_q_dt = Some(qkv.q.dtype());
            for &phys in &plan.target_blocks[plan.first_blk..plan.need_blocks] {
                self.pool.check_writable_block(phys)?;
            }
        }

        if let Some(sealed) = &mut self.pending_sealed {
            if exec_mode != ExecMode::Fast {
                return Err(Error::Unsupported(paged_sealed::ERR_MODE.into()));
            }
            if attn == AttnImpl::Flash && self.pool.head_dim > crate::flash::MAX_D {
                return Err(Error::Unsupported(format!(
                    "paged_kv: --attn flash requires head_dim <= 512 (got {})",
                    self.pool.head_dim
                )));
            }
            let mut next_pool = sealed.clone();
            let mut staged = Vec::with_capacity(b);
            if pre_rope.is_some_and(|p| p.len() != b) {
                return Err(Error::InvalidArgument("paged sealed KV pre-RoPE batch size mismatch".into()));
            }
            for (s, (&qkv, plan)) in slot_qkv.iter().zip(&self.slots).enumerate() {
                let pre = pre_rope.map(|p| &p[s]);
                if pre.is_some_and(|(q, k)| q.shape() != qkv.q.shape() || q.dtype() != qkv.q.dtype() || k.shape() != qkv.k.shape()
                    || q.device() != qkv.q.device() || k.device() != qkv.k.device())
                {
                    return Err(Error::InvalidArgument("paged sealed KV pre-RoPE tensor shape or device mismatch".into()));
                }
                let before = self.seqs[s].raw.as_ref().ok_or_else(|| Error::Internal("missing sealed raw slot".into()))?;
                let (raw, fresh) = next_pool.write(layer, &before[layer],
                    &plan.target_blocks, plan.start_pos, qkv, pre, self.pool.dtype)?;
                staged.push((raw, fresh));
            }
            let mut out = Vec::with_capacity(b);
            for (s, ((raw, fresh), plan)) in staged.iter_mut().zip(&self.slots).enumerate() {
                let pre_q = pre_rope.map(|p| &p[s].0);
                let bypass = bypass_sparse.and_then(|bs| bs.get(s).copied()).unwrap_or(false);
                let sr = if bypass {
                    None
                } else {
                    spill_routes
                        .and_then(|rs| rs.get(s))
                        .and_then(|ls| ls.get(layer))
                        .and_then(Option::as_ref)
                        .map(|r| paged_sealed::ops::SpillRouteArg {
                            residency_bitmap: &r.residency_bitmap,
                            lambda_per_layer: &r.lambda_per_layer,
                            kappa: r.kappa,
                            selected_out: r.selected_out.clone(),
                            deferred_out: r.deferred_out.clone(),
                        })
                };
                let o = next_pool.attend(layer, raw, fresh.as_ref(), &plan.target_blocks, plan.start_pos,
                    slot_qkv[s].q, pre_q, scale, bypass, sr)?;
                out.push(o);
            }
            *sealed = next_pool;
            for (s, (raw, _)) in staged.into_iter().enumerate() {
                self.pending_raw[s][layer] = raw;
            }
            self.written_layers[layer] = true;
            return Ok(out);
        }

        // Chain writes linearly: pool[l] -> copy_block* -> write(0) -> ... -> write(B-1) = p_final.
        for (qkv, plan) in slot_qkv.iter().zip(&self.slots) {
            let k_dt = if qkv.k.dtype() != self.pool.dtype { qkv.k.try_astype(self.pool.dtype)? } else { qkv.k.clone() };
            let v_dt = if qkv.v.dtype() != self.pool.dtype { qkv.v.try_astype(self.pool.dtype)? } else { qkv.v.clone() };
            let bids = plan.write_block_ids.as_ref()
                .ok_or_else(|| Error::Internal("PagedBatchWriteTx: missing block_ids for non-empty append".into()))?;
            let (next_k, next_v) = super::super::tq4::paged_write_layer_planes(
                layer, &self.pending_k[layer], &self.pending_v[layer],
                &k_dt, &v_dt, bids, self.pool.block_size, plan.start_pos, self.pool.quant,
            )?;
            self.pending_k[layer] = next_k;
            self.pending_v[layer] = next_v;
        }

        // Attend strictly off p_final using post-append views.
        let mut post_views = Vec::with_capacity(b);
        let mut offsets = Vec::with_capacity(b);
        let mut dec_slots = Vec::new();
        let mut prefill_slots = Vec::new();
        for (s, plan) in self.slots.iter().enumerate() {
            post_views.push(PagedSeqView { blocks: &plan.target_blocks, len: plan.start_pos + plan.t });
            offsets.push(u32_of(plan.start_pos, "context")?);
            if plan.t == 1 {
                dec_slots.push(s);
            } else {
                prefill_slots.push(s);
            }
        }

        let mut outs: Vec<Option<Array>> = vec![None; b];
        if !dec_slots.is_empty() {
            let q_dec = if dec_slots.len() == 1 {
                slot_qkv[dec_slots[0]].q.clone()
            } else {
                let q_refs: Vec<&Array> = dec_slots.iter().map(|&s| slot_qkv[s].q).collect();
                Array::try_concatenate(&q_refs, 0)?
            };
            let dec_views: Vec<PagedSeqView<'_>> = dec_slots.iter().map(|&s| post_views[s]).collect();
            let dec_offs: Vec<u32> = dec_slots.iter().map(|&s| offsets[s]).collect();
            let o_dec = self.pool.attend_planes_with_views(
                layer,
                &self.pending_k[layer],
                &self.pending_v[layer],
                &dec_views,
                &q_dec,
                scale,
                &dec_offs,
                attn,
                exec_mode,
            )?;
            if dec_slots.len() == 1 {
                outs[dec_slots[0]] = Some(o_dec);
            } else {
                for (k, &s) in dec_slots.iter().enumerate() {
                    outs[s] = Some(o_dec.try_slice(0, k, k + 1)?);
                }
            }
        }
        for s in prefill_slots {
            let o_s = if exact_full_causal_prefill && exec_mode == ExecMode::Exact && attn == AttnImpl::Exact && self.pool.quant.is_none() {
                self.pool.attend_dense_exact_causal_slot(
                    &self.pending_k[layer], &self.pending_v[layer], post_views[s], slot_qkv[s].q, scale, offsets[s],
                )?
            } else {
                self.pool.attend_planes_with_views(
                    layer, &self.pending_k[layer], &self.pending_v[layer], &[post_views[s]],
                    slot_qkv[s].q, scale, &[offsets[s]], attn, exec_mode,
                )?
            };
            outs[s] = Some(o_s);
        }

        self.written_layers[layer] = true;
        outs.into_iter()
            .map(|o| o.ok_or_else(|| Error::Internal("PagedBatchWriteTx: missing slot attention output".into())))
            .collect()
    }

    /// Verify in-place pool donation, evaluate `roots` + all pending pool planes in one `eval`,
    /// commit pool + all `seq.blocks`/`seq.len`, and only then release superseded CoW blocks.
    pub fn commit_with_roots(self, roots: &[&Array]) -> Result<()> {
        self.commit_with_block_roots(roots, Vec::new())
    }

    /// Materialize block groups inside the dense transaction, after commit validation.
    /// Pending writes target invisible append rows or reserved CoW blocks. An error discards
    /// their logical publication along with every staged recurrent state.
    pub(crate) fn commit_with_block_roots(mut self, roots: &[&Array], blocks: Vec<Vec<Array>>) -> Result<()> {
        let any_writes = self.slots.iter().any(|s| s.t > 0);
        if any_writes && !self.written_layers.iter().all(|&w| w) {
            return Err(Error::InvalidArgument(
                "PagedBatchWriteTx: not all layers written before commit".into(),
            ));
        }
        if self.pool.geom.has_recurrent {
            for (s, plan) in self.slots.iter().enumerate() {
                if plan.t == 0 {
                    continue;
                }
                let staged = self.staged_linear.get(s);
                for &rl in &self.pool.geom.recurrent_layers {
                    if !staged.and_then(|v| v.get(rl)).copied().unwrap_or(false) {
                        return Err(Error::Unsupported(format!(
                            "PagedBatchWriteTx: slot[{s}] missing staged recurrent state for layer {rl} before commit"
                        )));
                    }
                }
            }
        } else if self.slots.iter().zip(&self.seqs).any(|(plan, seq)| plan.t > 0 && seq.has_recurrent_state()) {
            return Err(Error::Unsupported(
                "PagedBatchWriteTx: recurrent sequence cannot commit without recurrent pool geometry".into(),
            ));
        }
        let plan_ts: Vec<usize> = self.slots.iter().map(|s| s.t).collect();
        let plan_spans: Vec<(usize, usize)> = if self.pool.geom.has_swa() {
            self.slots.iter().map(|s| (s.start_pos, s.t)).collect()
        } else {
            Vec::new()
        };
        self.swa.check_staged(&self.pool.geom, &self.seqs, &plan_ts)?;
        self.irope.check_staged(&self.pool.geom, &self.seqs, &plan_ts)?;
        if let Some(sealed) = &self.pending_sealed {
            let orig = self.pool.sealed.as_ref().ok_or_else(|| Error::Internal("missing committed sealed pool".into()))?;
            for (base, pending) in orig.arrays().zip(sealed.arrays()) {
                if base.ptr_id() != pending.ptr_id() && !pending.is_evaluated() && !base.donatable(2, 1) {
                    return Err(Error::InvalidArgument(super::super::tq4::ERR_PAGED_DONATION.into()));
                }
            }
            let mut refs = roots.to_vec();
            refs.extend(sealed.arrays());
            refs.extend(self.pending_raw.iter().flatten().flat_map(RawLayer::arrays));
            for slot in self.pending_linear.iter().flatten() {
                for st in slot.iter().flatten() { refs.push(&st.conv); refs.push(&st.s); }
            }
            crate::eval(&refs)?;
        } else if any_writes || !self.cow_new.is_empty() {
            let don_err = if self.pool.quant.is_some_and(|q| q.is_tq4()) {
                super::super::tq4::ERR_PAGED_DONATION
            } else {
                "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live"
            };
            for l in 0..self.pool.layers {
                if !self.pool.k_pool[l].paged_commit_donatable(&self.pending_k[l])
                    || !self.pool.v_pool[l].paged_commit_donatable(&self.pending_v[l])
                {
                    return Err(Error::InvalidArgument(don_err.into()));
                }
            }
            let mut refs: Vec<&Array> = Vec::with_capacity(roots.len() + self.pool.layers * 4);
            refs.extend_from_slice(roots);
            for l in 0..self.pool.layers {
                self.pending_k[l].push_arrays(&mut refs);
                self.pending_v[l].push_arrays(&mut refs);
            }
            for slot in self.pending_linear.iter().flatten() {
                for st in slot.iter().flatten() { refs.push(&st.conv); refs.push(&st.s); }
            }
            if self.pool.geom.has_swa() {
                for block in blocks {
                    let b_refs: Vec<&Array> = block.iter().collect();
                    crate::eval(&b_refs)?;
                }
                self.swa.push_eval_refs(&mut refs);
                self.swa.eval_with_donation(&mut self.seqs, &plan_spans, &refs)?;
            } else if self.pool.geom.has_irope() {
                self.irope.push_eval_refs(&mut refs);
                self.irope.eval_with_donation(&mut self.seqs, &plan_ts, blocks, &refs)?;
            } else {
                for block in blocks {
                    let b_refs: Vec<&Array> = block.iter().collect();
                    crate::eval(&b_refs)?;
                }
                crate::eval(&refs)?;
            }
        } else {
            let mut refs = roots.to_vec();
            for slot in self.pending_linear.iter().flatten() {
                for st in slot.iter().flatten() { refs.push(&st.conv); refs.push(&st.s); }
            }
            if !refs.is_empty() { crate::eval(&refs)?; }
        }
        self.pool.k_pool = std::mem::take(&mut self.pending_k);
        self.pool.v_pool = std::mem::take(&mut self.pending_v);
        self.pool.sealed = self.pending_sealed.take();
        if any_writes {
            for (seq, raw) in self.seqs.iter_mut().zip(self.pending_raw.drain(..)) { seq.raw = Some(raw); }
        }
        for ((seq, lin), plan) in self.seqs.iter_mut().zip(self.pending_linear.drain(..)).zip(&self.slots) {
            if plan.t > 0 && lin.is_some() { seq.linear = lin; }
        }
        if self.pool.geom.has_swa() { self.swa.commit(&mut self.seqs, &plan_ts); }
        if self.pool.geom.has_irope() { self.irope.commit(&mut self.seqs, &plan_ts); }
        for (seq, plan) in self.seqs.iter_mut().zip(self.slots.iter_mut()) {
            seq.blocks = std::mem::take(&mut plan.target_blocks);
            seq.len = plan.start_pos + plan.t;
        }
        if !self.cow_new.is_empty() {
            let mut alloc = lock_alloc(&self.pool.alloc);
            for &(_, _, old_id, _) in &self.cow_new {
                let _ = alloc.release(old_id);
            }
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for PagedBatchWriteTx<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut alloc = lock_alloc(&self.pool.alloc);
        for &(_, _, _, new_id) in &self.cow_new {
            let _ = alloc.release(new_id);
        }
        for &nid in &self.new_tail {
            let _ = alloc.release(nid);
        }
    }
}

impl PagedKvPool {
    /// Count the exact number of free physical blocks (CoW copies for shared partial tails
    /// `refcount > 1` plus newly allocated tail blocks) required by [`Self::begin_batch_append`]
    /// for `(seqs, counts)`.
    pub fn blocks_needed_for_append(&self, seqs: &[&PagedSeq], counts: &[usize]) -> usize {
        let alloc = lock_alloc(&self.alloc);
        let mut total = 0usize;
        for (seq, &t) in seqs.iter().zip(counts) {
            if t == 0 {
                continue;
            }
            let off = seq.len;
            let end = off.saturating_add(t);
            let first_blk = seq.first_write_block(off);
            let need_blocks = seq.blocks_for_len(end);
            for &id in seq.blocks.iter().take(need_blocks).skip(first_blk) {
                if alloc.refcount(id) > 1 {
                    total = total.saturating_add(1);
                }
            }
            total = total.saturating_add(need_blocks.saturating_sub(seq.blocks.len()));
        }
        total
    }

    /// Atomically begin a batched append+attend transaction across `B` sequences (`seqs.len() == counts.len()`).
    ///
    /// Reserves CoW blocks (giving distinct CoW copies to every slot sharing a partial tail block
    /// `refcount >= 2`) and new tail blocks under a single allocator lock, encodes single-block
    /// CoW copies into pending pool planes, and leaves every `seq` untouched until
    /// [`PagedBatchWriteTx::commit_with_roots`] succeeds.
    pub fn begin_batch_append<'a>(
        &'a mut self,
        seqs: &'a mut [&mut PagedSeq],
        counts: &[usize],
    ) -> Result<PagedBatchWriteTx<'a>> {
        let b = seqs.len();
        if b == 0 || b != counts.len() {
            return Err(Error::InvalidArgument(
                "begin_batch_append: seqs and counts must be non-empty and equal length".into(),
            ));
        }
        let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(b);
        for (seq, &t) in seqs.iter().zip(counts) {
            if !Arc::ptr_eq(&seq.alloc, &self.alloc) {
                return Err(Error::InvalidArgument("PagedKvPool: sequence belongs to a different pool".into()));
            }
            if self.geom.has_recurrent && seq.linear.as_ref().is_none_or(|v| v.len() != self.geom.total_layers()) {
                return Err(Error::InvalidArgument(
                    "PagedKvPool: recurrent sequence missing matching linear state slots".into(),
                ));
            }
            if self.geom.has_swa() && seq.swa.as_ref().is_none_or(|v| v.len() != self.geom.swa_specs.len()) {
                return Err(Error::InvalidArgument("PagedKvPool: SWA sequence missing matching SWA ring slots".into()));
            }
            if self.geom.has_irope() && seq.irope.as_ref().is_none_or(|v| v.len() != self.geom.irope_specs.len()) {
                return Err(Error::InvalidArgument("PagedKvPool: iRoPE sequence missing matching iRoPE chunk slots".into()));
            }
            let off = seq.len;
            if seq.blocks_for_len(off) > seq.blocks.len() {
                return Err(Error::InvalidArgument(format!(
                    "paged_kv: seq.len {off} exceeds blocks*block_size {}",
                    seq.blocks.len() * self.block_size
                )));
            }
            let end = off
                .checked_add(t)
                .ok_or_else(|| Error::InvalidArgument("begin_batch_append: token length overflow".into()))?;
            ranges.push((off, t, seq.first_write_block(off), seq.blocks_for_len(end)));
        }

        if self.sealed.is_none() && counts.iter().any(|&t| t > 0) {
            let don_err = if self.quant.is_some_and(|q| q.is_tq4()) {
                super::super::tq4::ERR_PAGED_DONATION
            } else {
                "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live"
            };
            for l in 0..self.layers {
                if !self.k_pool[l].paged_exclusively_owned() || !self.v_pool[l].paged_exclusively_owned() {
                    return Err(Error::InvalidArgument(don_err.into()));
                }
            }
        }

        // Single allocator lock: inspect CoW targets + extra tails across all B slots atomically.
        let (cow_new, new_tail, slot_tails) = {
            let mut alloc = lock_alloc(&self.alloc);
            let mut cow_targets: Vec<(usize, usize, u32)> = Vec::new();
            let mut extra_per_slot: Vec<usize> = Vec::with_capacity(b);
            let mut total_extra = 0usize;
            for (s, (seq, &(_, t, first_blk, need_blocks))) in seqs.iter().zip(&ranges).enumerate() {
                if t == 0 {
                    extra_per_slot.push(0);
                    continue;
                }
                for (blk_idx, &id) in seq.blocks.iter().enumerate().take(need_blocks).skip(first_blk) {
                    let rc = alloc.refcount(id);
                    if rc == 0 {
                        return Err(Error::InvalidArgument(format!(
                            "PagedKvPool: write to shared or freed block {id} (refcount=0)"
                        )));
                    }
                    if rc > 1 {
                        cow_targets.push((s, blk_idx, id));
                    }
                }
                let extra = need_blocks.saturating_sub(seq.blocks.len());
                extra_per_slot.push(extra);
                total_extra = total_extra.saturating_add(extra);
            }
            let total_needed = cow_targets.len().saturating_add(total_extra);
            if total_needed > alloc.num_free() {
                return Err(Error::Unsupported(format!(
                    "PagedKvPool exhausted (need {total_needed} blocks, {} free)",
                    alloc.num_free()
                )));
            }
            let mut cow_new: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(cow_targets.len());
            let mut new_tail: Vec<u32> = Vec::with_capacity(total_extra);
            let mut slot_tails: Vec<Vec<u32>> = Vec::with_capacity(b);
            let rollback = |a: &mut BlockAllocator, cow: &[(usize, usize, u32, u32)], tail: &[u32]| {
                for &(_, _, _, nid) in cow {
                    let _ = a.release(nid);
                }
                for &nid in tail {
                    let _ = a.release(nid);
                }
            };
            for &(s, blk_idx, old_id) in &cow_targets {
                match alloc.alloc() {
                    Ok(new_id) => cow_new.push((s, blk_idx, old_id, new_id)),
                    Err(e) => {
                        rollback(&mut alloc, &cow_new, &new_tail);
                        return Err(e);
                    }
                }
            }
            for &extra in &extra_per_slot {
                let mut st = Vec::with_capacity(extra);
                for _ in 0..extra {
                    match alloc.alloc() {
                        Ok(new_id) => {
                            new_tail.push(new_id);
                            st.push(new_id);
                        }
                        Err(e) => {
                            rollback(&mut alloc, &cow_new, &new_tail);
                            return Err(e);
                        }
                    }
                }
                slot_tails.push(st);
            }
            (cow_new, new_tail, slot_tails)
        };

        let rollback_on_err = |alloc: &Mutex<BlockAllocator>, cow: &[(usize, usize, u32, u32)], tail: &[u32]| {
            let mut a = lock_alloc(alloc);
            for &(_, _, _, nid) in cow {
                let _ = a.release(nid);
            }
            for &nid in tail {
                let _ = a.release(nid);
            }
        };

        let mut slots = Vec::with_capacity(b);
        for (s, ((seq, &(start_pos, t, first_blk, need_blocks)), tail)) in
            seqs.iter().zip(&ranges).zip(slot_tails).enumerate()
        {
            let mut target_blocks = seq.blocks.clone();
            for &(cs, blk_idx, _, new_id) in &cow_new {
                if cs == s {
                    target_blocks[blk_idx] = new_id;
                }
            }
            target_blocks.extend_from_slice(&tail);
            let write_block_ids = if t > 0 && self.sealed.is_none() {
                let slice = &target_blocks[first_blk..need_blocks];
                match Array::from_indices(slice, &[slice.len()], self.device) {
                    Ok(a) => Some(a),
                    Err(e) => {
                        rollback_on_err(&self.alloc, &cow_new, &new_tail);
                        return Err(e);
                    }
                }
            } else {
                None
            };
            slots.push(BatchSlotPlan { start_pos, t, first_blk, need_blocks, target_blocks, write_block_ids });
        }

        let mut pending_k = self.k_pool.clone();
        let mut pending_v = self.v_pool.clone();
        for &(_, _, old_id, new_id) in cow_new.iter().filter(|_| self.sealed.is_none()) {
            for l in 0..self.layers {
                let res = (|| -> Result<()> {
                    pending_k[l] = pending_k[l].paged_copy_block(old_id, new_id)?;
                    pending_v[l] = pending_v[l].paged_copy_block(old_id, new_id)?;
                    Ok(())
                })();
                if let Err(e) = res {
                    rollback_on_err(&self.alloc, &cow_new, &new_tail);
                    return Err(e);
                }
            }
        }

        let layers = self.layers;
        let pending_sealed = self.sealed.clone();
        let pending_raw = if self.sealed.is_some() {
            vec![vec![RawLayer::default(); layers]; seqs.len()]
        } else {
            Vec::new()
        };
        let pending_linear: Vec<Option<Vec<Option<LinearState>>>> =
            seqs.iter().map(|s| s.linear.clone()).collect();
        let staged_len = if self.geom.has_recurrent { self.geom.total_layers() } else { 0 };
        let staged_linear = vec![vec![false; staged_len]; seqs.len()];
        let swa = SwaBatchState::new(&self.geom, seqs);
        let irope = IropeBatchState::new(&self.geom, seqs);
        let seq_refs: Vec<&'a mut PagedSeq> = seqs.iter_mut().map(|s| &mut **s).collect();
        Ok(PagedBatchWriteTx {
            pool: self, seqs: seq_refs, slots, cow_new, new_tail, pending_k, pending_v,
            pending_sealed, pending_raw, pending_linear, staged_linear, swa, irope,
            written_layers: vec![false; layers], committed: false,
        })
    }
}
