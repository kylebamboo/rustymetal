//! Masked next-token losses and right-padded training batches.

use crate::grad::{register_custom_vjp, vjp};
use crate::nn::{Linear, LlamaModel};
use crate::{Array, BinaryOp, Dtype, Error, Result};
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

fn head_nll_chunk(head: &Linear, hc: &Array, ids_slice: &[u32], post: crate::muse::HeadPost) -> Result<Array> {
    let idx = Array::from_indices(ids_slice, &[ids_slice.len()], hc.device())?;
    post.apply(&head.forward(hc)?)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()
}

/// Per-target negative log-likelihoods `[n]` (`F32`) from gathered hidden rows `x_tgt` (`[n, D]`),
/// evaluated in checkpointed target-row chunks when `n > chunk` (`docs/FP_CONTRACT_CHUNKED_LOSS.md`).
pub(crate) fn target_nlls(model: &LlamaModel, x_tgt: &Array, ids: &[u32]) -> Result<Array> {
    let n = ids.len();
    let h = model.norm_hidden_for_logits(x_tgt)?;
    let head = model.head_linear();
    let post = model.head_post();
    let forced = LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
    let chunk = if forced > 0 { forced } else { LOSS_CHUNK_ROWS };
    if n <= chunk {
        return head_nll_chunk(head, &h, ids, post);
    }
    let mut parts = Vec::with_capacity(n.div_ceil(chunk));
    for lo in (0..n).step_by(chunk) {
        let hi = (lo + chunk).min(n);
        parts.push(head_nll_chunk(head, &h.try_slice(0, lo, hi)?, &ids[lo..hi], post)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    let out = Array::try_concatenate(&refs, 0)?;
    let ids_owned = ids.to_vec();
    match head {
        Linear::Dense { w, bias } => {
            let mut custom_ins = vec![h.clone(), w.clone()];
            if let Some(b) = bias {
                custom_ins.push(b.clone());
            }
            let (h_cap, w_cap, b_cap) = (h, w.clone(), bias.clone());
            register_custom_vjp(&out, custom_ins, move |g_nll, active| {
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
                    let gc = g_nll.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let raw_c = hc.try_matmul(&w_cap.try_t()?)?;
                    let b_ref = b_cap.clone();
                    let (_, g_tail) = vjp(
                        move |p| {
                            let y = match &b_ref {
                                Some(b) => p[0].try_binary(b, BinaryOp::Add)?,
                                None => p[0].clone(),
                            };
                            Ok(vec![post.apply(&y)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()?])
                        },
                        std::slice::from_ref(&raw_c),
                        std::slice::from_ref(&gc),
                    )?;
                    let g_raw = &g_tail[0];
                    if need_h {
                        gh_parts.push(g_raw.try_matmul(&w_cap)?);
                    }
                    if need_w {
                        let dw_c = g_raw.try_astype(Dtype::F32)?.try_t()?.try_matmul(&hc.try_astype(Dtype::F32)?)?;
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
            register_custom_vjp(&out, custom_ins, move |g_nll, active| {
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
                    let gc = g_nll.try_slice(0, lo, hi)?;
                    let idx = Array::from_indices(&ids_owned[lo..hi], &[hi - lo], hc.device())?;
                    let raw_c = match &head_cap {
                        Linear::Quantized { wq, scales, biases, group, bits, .. } => hc.try_quantized_matmul(wq, scales, biases, *group, *bits)?,
                        Linear::Gguf { w, .. } => hc.try_gguf_matmul(w)?,
                        Linear::Dense { .. } => return Err(Error::Internal("expected quantised head".into())),
                    };
                    let b_ref = b_cap.clone();
                    let (_, g_tail) = vjp(
                        move |p| {
                            let y = match &b_ref {
                                Some(b) => p[0].try_binary(b, BinaryOp::Add)?,
                                None => p[0].clone(),
                            };
                            Ok(vec![post.apply(&y)?.try_astype(Dtype::F32)?.try_log_softmax(-1)?.try_take_along_last(&idx)?.try_neg()?])
                        },
                        std::slice::from_ref(&raw_c),
                        std::slice::from_ref(&gc),
                    )?;
                    let g_raw = &g_tail[0];
                    if need_h {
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
