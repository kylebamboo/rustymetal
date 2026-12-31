//! Masked next-token losses and right-padded training batches.

mod head_route;
mod head_scores;

pub use head_scores::target_log_probs;
pub(crate) use head_scores::{detached_logps, exact_head_row, sample_shifted_row, sample_shifted_row_with_key, score_online_row, selected_logit};

use crate::array::train_trace::{self, Head, HeadOp, Phase, Role};
use head_scores::{ScoreTail, replay_head_tail};
use crate::grad::{register_custom_vjp_multi, vjp};
use crate::nn::{Linear, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, Result};
use std::borrow::Cow;
use std::cell::Cell;
use std::sync::atomic::Ordering;

/// Target rows per checkpointed vocabulary cross-entropy chunk (`docs/FP_CONTRACT_CHUNKED_LOSS.md`).
pub const LOSS_CHUNK_ROWS: usize = 128;

thread_local! {
    static LOSS_CHUNK_ROWS_FORCE_TLS: Cell<usize> = const { Cell::new(0) };
}

/// Test override for [`LOSS_CHUNK_ROWS`] (0 = default 128), scoped to the calling thread so
/// tests running in parallel in one binary cannot observe another test's override.
#[doc(hidden)]
pub static LOSS_CHUNK_ROWS_FORCE: LossChunkRowsForce = LossChunkRowsForce(());

/// Handle for the thread-local [`LOSS_CHUNK_ROWS_FORCE`] override; keeps the `store(value,
/// Ordering)` / `load(Ordering)` call shape of the former process-wide atomic.
#[doc(hidden)]
pub struct LossChunkRowsForce(());

impl LossChunkRowsForce {
    /// Set this thread's override (the ordering argument is accepted for call-site compatibility).
    pub fn store(&self, rows: usize, _order: Ordering) {
        LOSS_CHUNK_ROWS_FORCE_TLS.with(|c| c.set(rows));
    }

    /// This thread's override (`0` = use [`LOSS_CHUNK_ROWS`]).
    pub fn load(&self, _order: Ordering) -> usize {
        LOSS_CHUNK_ROWS_FORCE_TLS.with(|c| c.get())
    }
}

fn clone_linear(l: &Linear) -> Linear {
    match l {
        Linear::Dense { w, bias } => Linear::Dense { w: w.clone(), bias: bias.clone() },
        Linear::Quantized { wq, scales, biases, group, bits, bias } => Linear::Quantized {
            wq: wq.clone(),
            scales: scales.clone(),
            biases: biases.clone(),
            group: *group,
            bits: *bits,
            bias: bias.clone(),
        },
        Linear::Gguf { w, bias } => Linear::Gguf { w: w.clone(), bias: bias.clone() },
    }
}

fn score_head_chunk(head: &Linear, hc: &Array, ids_slice: &[u32], post: crate::muse::HeadPost, route: Head, tail: ScoreTail) -> Result<Vec<Array>> {
    let idx = Array::from_indices(ids_slice, &[ids_slice.len()], hc.device())?;
    let raw = {
        let _projection = train_trace::role(Role::Head(route, HeadOp::Projection));
        head.forward(hc)?
    };
    let logits = {
        let _post = train_trace::role(Role::Head(route, HeadOp::Post));
        post.apply(&raw)?.try_astype(Dtype::F32)?
    };
    let _tail = train_trace::role(Role::Head(route, HeadOp::Tail));
    tail.score(&logits, &idx, true, tail.has_lse())
}

/// Per-target negative log-likelihoods `[n]` (`F32`) from gathered hidden rows `x_tgt` (`[n, D]`),
/// evaluated in checkpointed target-row chunks when `n > chunk` (`docs/FP_CONTRACT_CHUNKED_LOSS.md`).
pub(crate) fn target_nlls(model: &LlamaModel, x_tgt: &Array, ids: &[u32]) -> Result<Array> {
    Ok(target_scores(model, x_tgt, ids, ScoreTail::Nll)?.remove(0))
}

/// Temperature-aware shifted target NLL through the standard chunked head.
pub(crate) fn tempered_target_nlls(
    model: &LlamaModel, hidden: &Array, ids: &[u32], temperature: f32,
) -> Result<Array> {
    let tail = ScoreTail::TemperedNll { temperature_bits: temperature.to_bits() };
    Ok(target_scores(model, hidden, ids, tail)?.remove(0))
}

fn target_scores(
    model: &LlamaModel, x_tgt: &Array, ids: &[u32], tail: ScoreTail,
) -> Result<Vec<Array>> {
    let _forward = train_trace::phase(Phase::Forward);
    let n = ids.len();
    let h = model.norm_hidden_for_logits(x_tgt)?;
    let head = model.try_head_linear()?;
    let post = model.head_post();
    let tied = model.lm_head.is_none();
    let vocab = head_route::vocab(head);
    let forced = LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
    let chunk = if forced > 0 { forced } else { LOSS_CHUNK_ROWS };
    if n <= chunk {
        return score_head_chunk(head, &h, ids, post, head_route::geometry(&h, vocab, tied, (0, n)), tail);
    }
    let mut parts = vec![Vec::with_capacity(n.div_ceil(chunk)); 1 + usize::from(tail.has_lse())];
    for lo in (0..n).step_by(chunk) {
        let hi = (lo + chunk).min(n);
        let hc = h.try_slice(0, lo, hi)?;
        let route = head_route::geometry(&hc, vocab, tied, (lo, hi));
        for (column, score) in parts.iter_mut().zip(score_head_chunk(head, &hc, &ids[lo..hi], post, route, tail)?) {
            column.push(score);
        }
    }
    let out = parts.iter().map(|column| {
        let refs: Vec<&Array> = column.iter().collect();
        Array::try_concatenate(&refs, 0)
    }).collect::<Result<Vec<_>>>()?;
    let ids_owned = ids.to_vec();
    match head {
        Linear::Dense { w, bias } => {
            let mut custom_ins = vec![h.clone(), w.clone()];
            if let Some(b) = bias {
                custom_ins.push(b.clone());
            }
            let (h_cap, w_cap, b_cap) = (h, w.clone(), bias.clone());
            register_custom_vjp_multi(&out, custom_ins, move |g_scores, active| {
                let need_h = active.contains(&h_cap.ptr_id());
                let need_w = active.contains(&w_cap.ptr_id());
                let need_b = b_cap.as_ref().is_some_and(|b| active.contains(&b.ptr_id()));
                let n_ins = 2 + usize::from(b_cap.is_some());
                if !need_h && !need_w && !need_b {
                    return Ok(vec![None; n_ins]);
                }
                let mut gh_parts = Vec::new();
                let mut acc_w: Option<Array> = None;
                let mut acc_b: Option<Array> = None;
                for lo in (0..n).step_by(chunk) {
                    let hi = (lo + chunk).min(n);
                    let hc = h_cap.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let mut route = head_route::geometry(&hc, vocab, tied, (lo, hi));
                    if tail == ScoreTail::Nll && train_trace::owner().is_some() {
                        route = head_route::classify_dense(
                            route, &hc, &w_cap, b_cap.is_some(), need_w || need_b,
                            post.vocab_slice.is_none_or(|v| v == vocab),
                        );
                    }
                    let (projection_input, raw_c) = {
                        let _projection = head_route::replay(route, HeadOp::Projection);
                        if tail == ScoreTail::Nll {
                            (Cow::Borrowed(&hc), hc.try_matmul(&w_cap.try_t()?)?)
                        } else {
                            Linear::project_dense(&hc, &w_cap, crate::MatmulImpl::Exact)?
                        }
                    };
                    let g_tail = replay_head_tail(tail, route, &raw_c, b_cap.as_ref(), &idx, post, g_scores)?;
                    let g_raw = &g_tail;
                    if need_h {
                        let _dh = head_route::hidden_gradient(route);
                        let dh = if raw_c.dtype() != projection_input.dtype() {
                            // The F32-output matmul VJP casts to its narrowed input before
                            // the forward activation cast's VJP widens back to the hidden dtype.
                            g_raw.try_matmul(&w_cap.try_astype(raw_c.dtype())?)?
                                .try_astype(projection_input.dtype())?.try_astype(hc.dtype())?
                        } else {
                            g_raw.try_matmul(&w_cap)?
                        };
                        gh_parts.push(dh);
                    }
                    if need_w {
                        let dw_c = g_raw.try_astype(Dtype::F32)?.try_t()?.try_matmul(&projection_input.try_astype(Dtype::F32)?)?;
                        acc_w = Some(match acc_w {
                            None => dw_c,
                            Some(prev) => prev.try_binary(&dw_c, BinaryOp::Add)?,
                        });
                    }
                    if need_b {
                        let db_c = g_raw.try_astype(Dtype::F32)?.try_sum_axes(&[0], false)?;
                        acc_b = Some(match acc_b {
                            None => db_c,
                            Some(prev) => prev.try_binary(&db_c, BinaryOp::Add)?,
                        });
                    }
                }
                let gh = if need_h {
                    let refs: Vec<&Array> = gh_parts.iter().collect();
                    Some(Array::try_concatenate(&refs, 0)?)
                } else {
                    None
                };
                let gw = match acc_w {
                    Some(a) => Some(a.try_astype(w_cap.dtype())?),
                    None => None,
                };
                let mut res = vec![gh, gw];
                if let Some(b) = &b_cap {
                    res.push(match acc_b {
                        Some(a) => Some(a.try_astype(b.dtype())?),
                        None => None,
                    });
                }
                Ok(res)
            });
        }
        Linear::Quantized { bias, .. } | Linear::Gguf { bias, .. } => {
            let mut custom_ins = vec![h.clone()];
            if let Some(b) = bias {
                custom_ins.push(b.clone());
            }
            let (h_cap, b_cap, head_cap) = (h, bias.clone(), clone_linear(head));
            register_custom_vjp_multi(&out, custom_ins, move |g_scores, active| {
                let need_h = active.contains(&h_cap.ptr_id());
                let need_b = b_cap.as_ref().is_some_and(|b| active.contains(&b.ptr_id()));
                let n_ins = 1 + usize::from(b_cap.is_some());
                if !need_h && !need_b {
                    return Ok(vec![None; n_ins]);
                }
                let mut gh_parts = Vec::new();
                let mut acc_b: Option<Array> = None;
                for lo in (0..n).step_by(chunk) {
                    let hi = (lo + chunk).min(n);
                    let hc = h_cap.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let route = head_route::geometry(&hc, vocab, tied, (lo, hi));
                    let raw_c = {
                        let _projection = head_route::replay(route, HeadOp::Projection);
                        match &head_cap {
                            Linear::Quantized { wq, scales, biases, group, bits, .. } => hc.try_quantized_matmul(wq, scales, biases, *group, *bits)?,
                            Linear::Gguf { w, .. } => hc.try_gguf_matmul(w)?,
                            Linear::Dense { .. } => return Err(Error::Internal("expected quantised head".into())),
                        }
                    };
                    let g_tail = replay_head_tail(tail, route, &raw_c, b_cap.as_ref(), &idx, post, g_scores)?;
                    let g_raw = &g_tail;
                    if need_h {
                        let _dh = head_route::hidden_gradient(route);
                        let head_c = clone_linear(&head_cap);
                        let (_, cg) = vjp(
                            move |p| match &head_c {
                                Linear::Quantized { wq, scales, biases, group, bits, .. } => Ok(vec![p[0].try_quantized_matmul(wq, scales, biases, *group, *bits)?]),
                                Linear::Gguf { w, .. } => Ok(vec![p[0].try_gguf_matmul(w)?]),
                                Linear::Dense { .. } => Err(Error::Internal("expected quantised head".into())),
                            },
                            std::slice::from_ref(&hc),
                            std::slice::from_ref(g_raw),
                        )?;
                        gh_parts.push(cg[0].clone());
                    }
                    if need_b {
                        let db_c = g_raw.try_astype(Dtype::F32)?.try_sum_axes(&[0], false)?;
                        acc_b = Some(match acc_b {
                            None => db_c,
                            Some(prev) => prev.try_binary(&db_c, BinaryOp::Add)?,
                        });
                    }
                }
                let gh = if need_h {
                    let refs: Vec<&Array> = gh_parts.iter().collect();
                    Some(Array::try_concatenate(&refs, 0)?)
                } else {
                    None
                };
                let mut res = vec![gh];
                if let Some(b) = &b_cap {
                    res.push(match acc_b {
                        Some(a) => Some(a.try_astype(b.dtype())?),
                        None => None,
                    });
                }
                Ok(res)
            });
        }
    }
    Ok(out)
}

/// Loss mask for a prompt/completion pair: positions `>= prompt_len` (and >= 1) are targets.
pub fn completion_mask(prompt_len: usize, len: usize) -> Vec<bool> {
    (0..len).map(|t| t >= prompt_len.max(1)).collect()
}

/// Next-token cross-entropy of `model` (with its adapter) on `tokens`, averaged over the
/// targets `mask[t]` (docs/FP_CONTRACT.md "LoRA", training loss): a scalar f32 graph.
/// `mask[0]` must be false and at least one position a target.
pub fn loss(model: &LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<Array> {
    let t = tokens.len();
    if mask.len() != t {
        return Err(Error::InvalidArgument(format!("loss mask has {} entries for {t} tokens", mask.len())));
    }
    if mask.first() == Some(&true) {
        return Err(Error::InvalidArgument("token 0 cannot be a target (nothing precedes it)".into()));
    }
    let targets: Vec<usize> = (1..t).filter(|&i| mask[i]).collect();
    let n = targets.len();
    if n == 0 {
        return Err(Error::InvalidArgument("the loss mask selects no target token".into()));
    }
    if n >= 1 << 24 {
        return Err(Error::Unsupported("more than 2^24 target tokens".into()));
    }
    let dev = model.device;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("sequence beyond 2^32 tokens".into()));
    let rows: Vec<u32> = targets.iter().map(|&i| to_u32(i - 1)).collect::<Result<_>>()?;
    let ids: Vec<u32> = targets.iter().map(|&i| tokens[i]).collect();
    // every other token is checked by the embedding; targets are only ever gathered
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let x = model.hidden_states(&tokens[..t - 1])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    let nll = target_nlls(model, &x, &ids)?;
    nll.try_sum(-1)?.try_binary(&Array::scalar(n as f32, dev)?, BinaryOp::Div)
}

/// [`loss`] with deterministic LoRA dropout active for `(step, micro_batch)`
/// (docs/FP_CONTRACT_LORA_DROPOUT.md). When `config.dropout == 0.0` this is bit-identical to
/// [`loss`].
pub fn loss_with_dropout(model: &LlamaModel, tokens: &[u32], mask: &[bool], step: u32, micro_batch: u32) -> Result<Array> {
    let _guard = model.adapter.as_ref().map(|ad| ad.dropout_guard(step, micro_batch)).transpose()?;
    loss(model, tokens, mask)
}

/// A right-padded micro-batch of training sequences (docs/FP_CONTRACT.md "LoRA", padded
/// batch): each sequence with its target mask, and the pad id filling every row of the
/// forward input up to the longest sequence. Pads are never targets.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    seqs: Vec<(Vec<u32>, Vec<bool>)>,
    pad_id: u32,
    targets: usize,
}

impl Batch {
    /// `seqs`: `(tokens, mask)` pairs, in order (the order of the loss's targets). Each sequence
    /// is non-empty, its mask has one entry per token and `mask[0]` is false; the batch has at
    /// least one target (and fewer than 2^24). `pad_id` must be a valid token id (e.g. 0 or the
    /// tokenizer's pad; checked against the vocabulary by the forward).
    pub fn new(seqs: Vec<(Vec<u32>, Vec<bool>)>, pad_id: u32) -> Result<Batch> {
        if seqs.is_empty() {
            return Err(Error::InvalidArgument("empty batch".into()));
        }
        let mut targets = 0usize;
        for (i, (t, m)) in seqs.iter().enumerate() {
            if t.is_empty() {
                return Err(Error::InvalidArgument(format!("sequence {i} of the batch is empty")));
            }
            if m.len() != t.len() {
                return Err(Error::InvalidArgument(format!("sequence {i}: loss mask has {} entries for {} tokens", m.len(), t.len())));
            }
            if m[0] {
                return Err(Error::InvalidArgument(format!("sequence {i}: token 0 cannot be a target (nothing precedes it)")));
            }
            targets += m.iter().filter(|&&b| b).count();
        }
        if targets == 0 {
            return Err(Error::InvalidArgument("the batch's masks select no target token".into()));
        }
        if targets >= 1 << 24 {
            return Err(Error::Unsupported("more than 2^24 target tokens".into()));
        }
        Ok(Batch { seqs, pad_id, targets })
    }

    /// A batch of one sequence (no padding).
    pub fn single(tokens: &[u32], mask: &[bool]) -> Result<Batch> {
        Batch::new(vec![(tokens.to_vec(), mask.to_vec())], 0)
    }

    /// Sequences.
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    /// Always false (a batch has at least one sequence).
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    /// Target tokens (the loss's divisor).
    pub fn targets(&self) -> usize {
        self.targets
    }

    /// Real (non-pad) tokens over all sequences.
    pub fn tokens(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).sum()
    }

    /// Forward width W = longest sequence − 1 (the forward input is [B, W]).
    pub fn width(&self) -> usize {
        self.seqs.iter().map(|(t, _)| t.len()).max().unwrap_or(1) - 1
    }

    /// The pad id.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// The forward input [B·W], row-major: each row `tokens[..len - 1]`, then pad ids (right
    /// padding).
    pub fn input_ids(&self) -> Vec<u32> {
        let w = self.width();
        let mut out = Vec::with_capacity(self.len() * w);
        for (t, _) in &self.seqs {
            out.extend_from_slice(&t[..t.len() - 1]);
            out.resize(out.len() + w + 1 - t.len(), self.pad_id);
        }
        out
    }

    /// `[B·W]` right-padding mask (`1` = pad, `0` = real), or `None` when every sequence fills `W`.
    pub fn pad_mask(&self) -> Option<Vec<u32>> {
        let w = self.width();
        if self.seqs.iter().all(|(t, _)| t.len() - 1 == w) {
            return None;
        }
        let mut out = Vec::with_capacity(self.len() * w);
        for (t, _) in &self.seqs {
            let real = t.len() - 1;
            out.extend(std::iter::repeat_n(0u32, real));
            out.extend(std::iter::repeat_n(1u32, w - real));
        }
        Some(out)
    }

    pub(crate) fn prompt_slice(&self, index: usize, prompt_len: usize) -> &[u32] {
        &self.seqs[index].0[..prompt_len]
    }

    pub(crate) fn singleton_sequence(&self) -> Option<(&[u32], &[bool])> {
        let [(tokens, mask)] = self.seqs.as_slice() else { return None };
        Some((tokens, mask))
    }

    /// The targets in loss order (sequence, then position): (flattened input row, label).
    pub fn target_rows(&self) -> Vec<(usize, u32)> {
        let w = self.width();
        let mut out = vec![];
        for (b, (t, m)) in self.seqs.iter().enumerate() {
            out.extend((1..t.len()).filter(|&i| m[i]).map(|i| (b * w + i - 1, t[i])));
        }
        out
    }
}

/// Sum of the next-token NLL over every target of `batch` (docs/FP_CONTRACT.md "LoRA",
/// batched loss): one fixed-tree f32 sum over the targets in (sequence, position) order. A
/// scalar f32 graph.
pub fn batch_nll_sum(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("the batch has no token to predict from".into()));
    }
    let tr = batch.target_rows();
    let n = tr.len();
    let dev = model.device;
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let pad = batch.pad_mask().map(|m| Array::from_indices(&m, &[b, w], dev)).transpose()?;
    let x = model.hidden_states_batch_padded(&batch.input_ids(), b, pad.as_ref())?.try_reshape(&[b * w, model.config.hidden_size])?;
    let x = x.try_take_rows(&Array::from_indices(&rows, &[n], dev)?)?;
    target_nlls(model, &x, &ids)?.try_sum(-1)
}

/// Mean next-token cross-entropy over every target of `batch`: `div(batch_nll_sum, f32(n))`
/// with n the batch's target count (the token-weighted mean). For a batch of one sequence the
/// graph is [`loss`]'s, bit for bit.
pub fn batch_loss(model: &LlamaModel, batch: &Batch) -> Result<Array> {
    batch_nll_sum(model, batch)?.try_binary(&Array::scalar(batch.targets() as f32, model.device)?, BinaryOp::Div)
}

/// Validate `--loop-aux-exit-weight` (`0.0 <= w <= 0.5`) and, when `w > 0.0`, enforce the
/// single-span `num_passes >= 2` preflight guard (`Ok(Some(P))` when active, `Ok(None)` when `0.0`).
pub fn validate_loop_aux_exit_weight(model: &LlamaModel, weight: f32) -> Result<Option<usize>> {
    if !weight.is_finite() || !(0.0..=0.5).contains(&weight) {
        return Err(Error::InvalidArgument(format!(
            "lora-train: --loop-aux-exit-weight must be finite in [0.0, 0.5], got {weight}"
        )));
    }
    if weight == 0.0 {
        return Ok(None);
    }
    if model.glm5.is_some() {
        return Err(Error::InvalidArgument(format!(
            "lora-train: --loop-aux-exit-weight {weight} is not supported for GLM 5.4 (only Inkling-2 and Nanbeige)"
        )));
    }
    let spans = model.looped_layer_spans();
    if spans.len() != 1 || spans[0].num_passes < 2 {
        return Err(Error::InvalidArgument(format!(
            "lora-train: --loop-aux-exit-weight {weight} requires a single-span looped model with num_passes >= 2 (found {} span(s))",
            spans.len()
        )));
    }
    Ok(Some(spans[0].num_passes))
}

/// Deterministically sample an early exit pass `k in 1..=num_passes - 1` from
/// `(seed, global_step, micro_idx)` so `exit 75` yield-resume stays `0-ULP` bit-identical.
pub fn sample_aux_exit_pass(seed: u64, global_step: u32, micro_idx: u32, num_passes: usize) -> Result<usize> {
    if num_passes < 2 {
        return Err(Error::InvalidArgument(format!(
            "sample_aux_exit_pass requires num_passes >= 2, got {num_passes}"
        )));
    }
    let mut z = seed
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((u64::from(global_step) << 32) | u64::from(micro_idx));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let range = (num_passes - 1) as u64;
    Ok(1 + (z % range) as usize)
}

/// Sum of next-token NLLs `(total_nll_sum, main_nll_sum, aux_nll_sum)` for `batch` with an
/// auxiliary early exit at pass `aux_pass` (`1..=P - 1`) weighted by `aux_weight`, where
/// `total_nll_sum = main_nll_sum + aux_weight * aux_nll_sum` and both terms reuse the
/// unmasked-row `LOSS_CHUNK_ROWS = 128` chunked-CE custom VJP.
pub fn batch_nll_sum_with_aux(
    model: &LlamaModel,
    batch: &Batch,
    aux_pass: usize,
    aux_weight: f32,
) -> Result<(Array, Array, Array)> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("the batch has no token to predict from".into()));
    }
    let tr = batch.target_rows();
    let n = tr.len();
    let dev = model.device;
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |val: usize| u32::try_from(val).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| to_u32(r)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    let b = batch.len();
    let pad = batch.pad_mask().map(|m| Array::from_indices(&m, &[b, w], dev)).transpose()?;
    let (x_main, x_aux_opt) = model.hidden_states_batch_with_aux_exit(&batch.input_ids(), b, pad.as_ref(), Some(aux_pass))?;
    let x_aux = x_aux_opt.ok_or_else(|| Error::Internal("missing auxiliary hidden states".into()))?;
    let rows_arr = Array::from_indices(&rows, &[n], dev)?;
    let d = model.config.hidden_size;
    let xm = x_main.try_reshape(&[b * w, d])?.try_take_rows(&rows_arr)?;
    let xa = x_aux.try_reshape(&[b * w, d])?.try_take_rows(&rows_arr)?;
    let main_sum = target_nlls(model, &xm, &ids)?.try_sum(-1)?;
    let aux_sum = target_nlls(model, &xa, &ids)?.try_sum(-1)?;
    let w_arr = Array::scalar(aux_weight, dev)?;
    let total_sum = main_sum.try_binary(&aux_sum.try_binary(&w_arr, BinaryOp::Mul)?, BinaryOp::Add)?;
    Ok((total_sum, main_sum, aux_sum))
}

/// Mean `(total_loss, main_loss, aux_loss)` for `batch` with auxiliary early-pass exit `aux_pass`.
pub fn batch_loss_with_aux(
    model: &LlamaModel,
    batch: &Batch,
    aux_pass: usize,
    aux_weight: f32,
) -> Result<(Array, Array, Array)> {
    let (total_sum, main_sum, aux_sum) = batch_nll_sum_with_aux(model, batch, aux_pass, aux_weight)?;
    let denom = Array::scalar(batch.targets() as f32, model.device)?;
    Ok((
        total_sum.try_binary(&denom, BinaryOp::Div)?,
        main_sum.try_binary(&denom, BinaryOp::Div)?,
        aux_sum.try_binary(&denom, BinaryOp::Div)?,
    ))
}
