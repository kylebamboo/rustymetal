//! Overflow-safe `log_sigmoid_f32`, cancellation-free `log1mexp_neg_f32`, single-model
//! `DetachedRefGuard` reference NLL evaluation, and DPO / SimPO / ORPO batch losses
//! (`docs/FP_CONTRACT_DPO.md` §1–§3).

use super::objective::{ObjectiveTerms, TOKEN_REF_ERROR, apo_pair_terms, weighted_pair_terms};
use super::{DpoConfig, PreferenceBatch, PreferenceLossKind};
use crate::lora::{Batch, LoraAdapter, SuspendedRef, target_log_probs, target_nlls};
use crate::nn::LlamaModel;
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// Exact overflow-safe `log(1 / (1 + exp(-z)))` on `F32` arrays (`docs/FP_CONTRACT_DPO.md` §2.1):
/// uses one `CompareOp::Lt(z, 0.0)` mask for both `a = -|z| <= 0` and `m = min(z, 0)`, so `exp`
/// never overflows and the VJP at `z = ±0.0` is `0.5_f32` bit-for-bit.
pub fn log_sigmoid_f32(z: &Array) -> Result<Array> {
    if z.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("log_sigmoid_f32 expects F32, got {:?}", z.dtype())));
    }
    let dev = z.device();
    let zero = Array::scalar(0.0, dev)?;
    let one = Array::scalar(1.0, dev)?;
    let neg = z.try_compare(&zero, CompareOp::Lt)?;
    let a = Array::try_where(&neg, z, &z.try_neg()?)?;
    let m = Array::try_where(&neg, z, &zero)?;
    let soft = one.try_binary(&a.try_exp()?, BinaryOp::Add)?.try_log()?;
    m.try_binary(&soft, BinaryOp::Sub)
}

/// Accurate `log(1 - exp(-a))` for `a >= 0` (`F32`, `docs/FP_CONTRACT_DPO.md` §2.2):
/// uses 3-term series `log(a) - a/2 + a^2/24` for `a < 1e-2` (`< 10^-4` ULP truncation error,
/// avoiding `exp(-a) == 1.0 -> log(0) = -inf`) and `log(1 - exp(-a))` for `a >= 1e-2`.
pub fn log1mexp_neg_f32(a: &Array) -> Result<Array> {
    if a.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!("log1mexp_neg_f32 expects F32, got {:?}", a.dtype())));
    }
    let dev = a.device();
    let s = |v: f32| Array::scalar(v, dev);
    let ac = a.try_maximum(&s(1e-30)?)?;
    let small = ac.try_compare(&s(1e-2)?, CompareOp::Lt)?;
    let a2 = ac.try_binary(&ac, BinaryOp::Mul)?;
    let approx = ac
        .try_log()?
        .try_binary(&ac.try_binary(&s(0.5)?, BinaryOp::Mul)?, BinaryOp::Sub)?
        .try_binary(&a2.try_binary(&s(1.0 / 24.0)?, BinaryOp::Mul)?, BinaryOp::Add)?;
    let a_hi = Array::try_where(&small, &s(1e-2)?, &ac)?;
    let exact = s(1.0)?.try_binary(&a_hi.try_neg()?.try_exp()?, BinaryOp::Sub)?.try_log()?;
    Array::try_where(&small, &approx, &exact)
}

/// RAII guard suspending `model.adapter`, any installed `modules_to_save` weights, and the
/// checkpoint schedule for a zero-extra-RAM `no_grad` reference forward pass (`docs/FP_CONTRACT_DPO.md` §1).
pub(crate) struct DetachedRefGuard<'a> {
    pub(crate) model: &'a mut LlamaModel,
    state: Option<SuspendedRef>,
    mode: Option<crate::ExecMode>,
    exact_impls: Option<(crate::MatmulImpl, crate::AttnImpl)>,
    checkpoint_every: usize,
    checkpoint_mask: Option<Vec<bool>>,
    sac_enabled: bool,
}

impl<'a> DetachedRefGuard<'a> {
    pub(super) fn enter(model: &'a mut LlamaModel) -> Result<Self> {
        if model.install_in_progress {
            return Err(Error::InvalidArgument("adapter install is in progress".into()));
        }
        let state = LoraAdapter::suspend_for_ref(model)?;
        let checkpoint_every = std::mem::take(&mut model.checkpoint_every);
        let checkpoint_mask = model.checkpoint_mask.take();
        let sac_enabled = std::mem::take(&mut model.sac_enabled);
        Ok(DetachedRefGuard { model, state, mode: None, exact_impls: None, checkpoint_every, checkpoint_mask, sac_enabled })
    }

    /// Online reference evaluation requires an installed adapter and Exact execution.
    pub(crate) fn enter_online(model: &'a mut LlamaModel) -> Result<Self> {
        if model.adapter.is_none() {
            return Err(Error::InvalidArgument("the model has no adapter to suspend".into()));
        }
        let mut guard = Self::enter(model)?;
        guard.mode = Some(std::mem::replace(&mut guard.model.exec_mode, crate::ExecMode::Exact));
        Ok(guard)
    }

    pub(crate) fn enter_prime(model: &'a mut LlamaModel) -> Result<Self> {
        let mut guard = Self::enter_online(model)?;
        guard.exact_impls = Some((
            std::mem::replace(&mut guard.model.matmul_impl, crate::MatmulImpl::Exact),
            std::mem::replace(&mut guard.model.attn_impl, crate::AttnImpl::Exact),
        ));
        Ok(guard)
    }
}

impl Drop for DetachedRefGuard<'_> {
    fn drop(&mut self) {
        self.model.checkpoint_every = self.checkpoint_every;
        self.model.checkpoint_mask = self.checkpoint_mask.take();
        self.model.sac_enabled = self.sac_enabled;
        if let Some(mode) = self.mode {
            self.model.exec_mode = mode;
        }
        if let Some((matmul, attention)) = self.exact_impls {
            self.model.matmul_impl = matmul;
            self.model.attn_impl = attention;
        }
        let st = self.state.take();
        LoraAdapter::resume_from_ref(self.model, st);
    }
}

pub(super) fn gather_batch_hidden(model: &LlamaModel, batch: &Batch) -> Result<(Array, Vec<u32>)> {
    let w = batch.width();
    if w == 0 {
        return Err(Error::InvalidArgument("preference batch has no token to predict from".into()));
    }
    let (rows, ids) = batch_targets(model, batch, 0)?;
    Ok((gather_batch_rows(model, batch, &rows)?, ids))
}

fn gather_batch_rows(model: &LlamaModel, batch: &Batch, rows: &[u32]) -> Result<Array> {
    let (b, w) = (batch.len(), batch.width());
    let pad = batch.pad_mask().map(|m| Array::from_indices(&m, &[b, w], model.device)).transpose()?;
    let x = model.hidden_states_batch_padded(&batch.input_ids(), b, pad.as_ref())?.try_reshape(&[b * w, model.config.hidden_size])?;
    gather_target_rows(&x, rows)
}

/// Packed FP32 scores in pair and target order. Offsets include the final end of the last
/// pair. Positions are token indices within the original unpadded sequence, including the prompt.
pub struct PackedPreferenceScores {
    pub logp: Array,
    pub lse: Option<Array>,
    pub pair_offsets: Vec<usize>,
    pub target_positions: Vec<usize>,
}

/// Score one side with the batch's admitted completion targets and dropout disabled.
pub fn score_preference_side(
    model: &LlamaModel, batch: &PreferenceBatch, chosen: bool, include_lse: bool,
) -> Result<PackedPreferenceScores> {
    let (side, counts) = if chosen {
        (&batch.chosen, &batch.chosen_counts)
    } else {
        (&batch.rejected, &batch.rejected_counts)
    };
    let (rows, ids) = batch_targets(model, side, 0)?;
    let _dropout_off = crate::lora::dropout_eval_guard();
    let x = gather_batch_rows(model, side, &rows)?;
    let (logp, lse) = target_log_probs(model, &x, &ids, include_lse)?;
    let mut pair_offsets = Vec::with_capacity(counts.len() + 1);
    pair_offsets.push(0);
    let mut offset = 0;
    for count in counts {
        offset += count;
        pair_offsets.push(offset);
    }
    let width = side.width();
    let target_positions = rows.into_iter().map(|row| row as usize % width + 1).collect();
    Ok(PackedPreferenceScores { logp, lse, pair_offsets, target_positions })
}

pub(super) fn batch_targets(model: &LlamaModel, batch: &Batch, origin: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    let tr = batch.target_rows();
    let v = model.head_post().vocab_slice.unwrap_or(model.config.vocab_size);
    if let Some(&(_, bad)) = tr.iter().find(|&&(_, id)| id as usize >= v) {
        return Err(Error::InvalidArgument(format!("target token id {bad} >= vocabulary size {v}")));
    }
    let to_u32 = |val: usize| u32::try_from(val).map_err(|_| Error::Unsupported("batch beyond 2^32 rows".into()));
    let rows: Vec<u32> = tr.iter().map(|&(r, _)| r.checked_sub(origin)
        .ok_or_else(|| Error::Internal("preference target precedes hidden row origin".into()))
        .and_then(to_u32)).collect::<Result<_>>()?;
    let ids: Vec<u32> = tr.iter().map(|&(_, id)| id).collect();
    Ok((rows, ids))
}

pub(super) fn gather_target_rows(x: &Array, rows: &[u32]) -> Result<Array> {
    x.try_take_rows(&Array::from_indices(rows, &[rows.len()], x.device())?)
}

pub(super) fn sum_segments(nlls: &Array, start: usize, counts: &[usize]) -> Result<Array> {
    let mut parts = Vec::with_capacity(counts.len());
    let mut off = start;
    for &c in counts {
        parts.push(nlls.try_slice(0, off, off + c)?.try_sum(-1)?.try_reshape(&[1])?);
        off += c;
    }
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 0)
    }
}

/// One sequence side's per-example completion NLL sums (`F32 [B]`): hidden states through the
/// active adapter's dropout slot (`(step, mb*2)` for chosen, `(step, mb*2+1)` for rejected), the
/// chunked cross-entropy [`target_nlls`], and per-example segment sums. Shared by
/// [`pair_nll_sums`] and the sequential checkpointed DPO backward
/// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §4).
pub(crate) fn side_nll_sums(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    chosen: bool,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<Array> {
    let (x, ids) = gather_side_hidden(model, batch, chosen, dropout_ctx)?;
    let nlls = target_nlls(model, &x, &ids)?;
    let counts = if chosen { &batch.chosen_counts } else { &batch.rejected_counts };
    sum_segments(&nlls, 0, counts)
}

fn gather_side_hidden(
    model: &LlamaModel, batch: &PreferenceBatch, chosen: bool, dropout_ctx: Option<(u32, u32)>,
) -> Result<(Array, Vec<u32>)> {
    let (seq, slot) = if chosen { (&batch.chosen, 0u32) } else { (&batch.rejected, 1u32) };
    let _g = match (model.adapter.as_ref(), dropout_ctx) {
        (Some(ad), Some((step, mb))) => Some(ad.dropout_guard(step, mb.saturating_mul(2).saturating_add(slot))?),
        _ => None,
    };
    gather_batch_hidden(model, seq)
}

pub(super) fn side_scores(
    model: &LlamaModel, batch: &PreferenceBatch, kind: PreferenceLossKind, chosen: bool,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<Array> {
    if kind != PreferenceLossKind::TokenWeighted {
        return side_nll_sums(model, batch, chosen, dropout_ctx);
    }
    let (x, ids) = gather_side_hidden(model, batch, chosen, dropout_ctx)?;
    Ok(target_log_probs(model, &x, &ids, false)?.0)
}

/// Compute per-example completion NLL sums `(nll_w, nll_l)` (`F32 [B]` each) by sequential
/// chosen-then-rejected checkpointed `target_nlls` passes: each sequence owns its chunked
/// cross-entropy macro-node, so only one sequence's head-row graph is live during backward
/// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §4, `docs/FP_CONTRACT_DPO.md` §3).
pub(crate) fn pair_nll_sums(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<(Array, Array)> {
    let nll_w = side_nll_sums(model, batch, true, dropout_ctx)?;
    let nll_l = side_nll_sums(model, batch, false, dropout_ctx)?;
    Ok((nll_w, nll_l))
}

/// Select the frozen policy for reference NLL evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefPolicyMode {
    /// Suspend the active adapter and its saved modules to score the base.
    BaseDetached,
    /// Keep the installed init adapter active for pre-training cache computation.
    AttachedInitAdapter,
}

struct AttachedRefGuard<'a> {
    model: &'a mut LlamaModel,
    checkpoint_every: usize,
    checkpoint_mask: Option<Vec<bool>>,
    sac_enabled: bool,
}

impl<'a> AttachedRefGuard<'a> {
    fn enter(model: &'a mut LlamaModel) -> Result<Self> {
        if model.adapter.is_none() {
            return Err(Error::InvalidArgument("attached init-adapter reference requires an installed adapter".into()));
        }
        let checkpoint_every = std::mem::take(&mut model.checkpoint_every);
        let checkpoint_mask = model.checkpoint_mask.take();
        let sac_enabled = std::mem::take(&mut model.sac_enabled);
        Ok(Self { model, checkpoint_every, checkpoint_mask, sac_enabled })
    }
}

impl Drop for AttachedRefGuard<'_> {
    fn drop(&mut self) {
        self.model.checkpoint_every = self.checkpoint_every;
        self.model.checkpoint_mask = self.checkpoint_mask.take();
        self.model.sac_enabled = self.sac_enabled;
    }
}

/// Evaluate and materialize the frozen policy's reference NLL sums (`F32 [B]` each).
/// Both modes disable gradient tracing, ignore adapter overrides, and score with dropout off.
pub fn policy_pair_nll_sums(
    model: &mut LlamaModel,
    batch: &PreferenceBatch,
    mode: RefPolicyMode,
) -> Result<(Array, Array)> {
    if batch.weighted.is_some() {
        return Err(Error::InvalidArgument(TOKEN_REF_ERROR.into()));
    }
    let _clear_override = crate::lora::clear_adapter_override();
    let _dropout_off = crate::lora::dropout_eval_guard();
    let evaluate = |model: &LlamaModel| {
        let (rw, rl) = pair_nll_sums(model, batch, None)?;
        crate::eval(&[&rw, &rl])?;
        Ok((rw, rl))
    };
    crate::grad::without_tracing(|| match mode {
        RefPolicyMode::BaseDetached => {
            let guard = DetachedRefGuard::enter(model)?;
            evaluate(guard.model)
        }
        RefPolicyMode::AttachedInitAdapter => {
            let guard = AttachedRefGuard::enter(model)?;
            evaluate(guard.model)
        }
    })
}

/// Evaluate frozen base reference NLL sums for online DPO.
pub fn ref_pair_nll_sums(model: &mut LlamaModel, batch: &PreferenceBatch) -> Result<(Array, Array)> {
    policy_pair_nll_sums(model, batch, RefPolicyMode::BaseDetached)
}

fn smoothed_bce(u: &Array, eps: f32) -> Result<Array> {
    if eps == 0.0 {
        return log_sigmoid_f32(u)?.try_neg();
    }
    let dev = u.device();
    let pos = log_sigmoid_f32(u)?.try_binary(&Array::scalar(1.0 - eps, dev)?, BinaryOp::Mul)?;
    let neg = log_sigmoid_f32(&u.try_neg()?)?.try_binary(&Array::scalar(eps, dev)?, BinaryOp::Mul)?;
    pos.try_binary(&neg, BinaryOp::Add)?.try_neg()
}

pub(super) fn check_batch_objective(
    batch: &PreferenceBatch, kind: PreferenceLossKind, has_refs: bool,
) -> Result<()> {
    if (batch.weighted.is_some() || kind == PreferenceLossKind::TokenWeighted)
        && (has_refs || kind.uses_reference_nlls())
    {
        return Err(Error::InvalidArgument(TOKEN_REF_ERROR.into()));
    }
    match (kind == PreferenceLossKind::TokenWeighted, batch.weighted.is_some()) {
        (true, false) => Err(Error::InvalidArgument("token-weighted loss requires a weighted preference batch".into())),
        (false, true) => Err(Error::InvalidArgument("a weighted preference batch requires token-weighted loss".into())),
        _ => Ok(()),
    }
}

pub(super) fn check_loss_inputs(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    refs: Option<(&Array, &Array)>,
) -> Result<()> {
    cfg.validate()?;
    check_batch_objective(batch, cfg.kind, refs.is_some())?;
    if cfg.kind == PreferenceLossKind::ApoDown || cfg.kind.requires_ref_cache() {
        let (w, l) = refs.ok_or_else(|| {
            Error::InvalidArgument(if cfg.kind.requires_ref_cache() { super::ref_eligibility::VFDPO_CACHE_REQUIRED } else { "APO-Down loss requires reference NLL sums" }.into())
        })?;
        let n = batch.len();
        if [w, l].iter().any(|a| a.dtype() != Dtype::F32 || a.shape() != [n] || a.device() != model.device) {
            return Err(Error::InvalidArgument(format!(
                "{} reference NLL sums must be F32 [{n}] on the model device",
                if cfg.kind.requires_ref_cache() { "VfDPO" } else { "APO-Down" }
            )));
        }
    }
    Ok(())
}

/// Returns `(pair_loss_sum, chosen_rewards, rejected_rewards)` (`F32 []`, `F32 [B]`, `F32 [B]`).
pub(crate) fn preference_loss_terms(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    ref_nlls: Option<(&Array, &Array)>,
    dropout_ctx: Option<(u32, u32)>,
) -> Result<ObjectiveTerms> {
    check_loss_inputs(model, batch, cfg, ref_nlls)?;
    let w = side_scores(model, batch, cfg.kind, true, dropout_ctx)?;
    let l = side_scores(model, batch, cfg.kind, false, dropout_ctx)?;
    terms_from_scores(model, batch, cfg, ref_nlls, &w, &l)
}

/// Objective terms from F32 pair NLLs or packed completion log probabilities.
pub(crate) fn terms_from_scores(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    ref_nlls: Option<(&Array, &Array)>,
    policy_w: &Array,
    policy_l: &Array,
) -> Result<ObjectiveTerms> {
    cfg.validate()?;
    let dev = model.device;
    let b = batch.len();
    let s = |v: f32| Array::scalar(v, dev);

    let (ell, r_w, r_l) = match cfg.kind {
        PreferenceLossKind::ApoDown => return apo_pair_terms(policy_w, policy_l, ref_nlls, &s(cfg.beta)?),
        PreferenceLossKind::TokenWeighted => return weighted_pair_terms(batch, policy_w, policy_l, ref_nlls, cfg, dev),
        PreferenceLossKind::Dpo | PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo => {
            let (rw_ref, rl_ref) = ref_nlls.ok_or_else(|| Error::InvalidArgument("DPO loss requires reference NLL sums".into()))?;
            let dw = rw_ref.try_binary(policy_w, BinaryOp::Sub)?;
            let dl = rl_ref.try_binary(policy_l, BinaryOp::Sub)?;
            let beta = s(cfg.beta)?;
            let rw = dw.try_binary(&beta, BinaryOp::Mul)?;
            let rl = dl.try_binary(&beta, BinaryOp::Mul)?;
            let u = beta.try_binary(&dw.try_binary(&dl, BinaryOp::Sub)?, BinaryOp::Mul)?;
            (smoothed_bce(&u, cfg.label_smoothing)?, rw, rl)
        }
        PreferenceLossKind::Simpo => {
            let cw: Vec<f32> = batch.chosen_counts.iter().map(|&c| c as f32).collect();
            let cl: Vec<f32> = batch.rejected_counts.iter().map(|&c| c as f32).collect();
            let sw = policy_w.try_binary(&Array::from_slice(&cw, &[b], dev)?, BinaryOp::Div)?.try_neg()?;
            let sl = policy_l.try_binary(&Array::from_slice(&cl, &[b], dev)?, BinaryOp::Div)?.try_neg()?;
            let beta = s(cfg.beta)?;
            let rw = sw.try_binary(&beta, BinaryOp::Mul)?;
            let rl = sl.try_binary(&beta, BinaryOp::Mul)?;
            let u = beta.try_binary(&sw.try_binary(&sl, BinaryOp::Sub)?, BinaryOp::Mul)?.try_binary(&s(cfg.gamma)?, BinaryOp::Sub)?;
            (smoothed_bce(&u, cfg.label_smoothing)?, rw, rl)
        }
        PreferenceLossKind::Orpo => {
            let cw: Vec<f32> = batch.chosen_counts.iter().map(|&c| c as f32).collect();
            let cl: Vec<f32> = batch.rejected_counts.iter().map(|&c| c as f32).collect();
            let aw = policy_w.try_binary(&Array::from_slice(&cw, &[b], dev)?, BinaryOp::Div)?;
            let al = policy_l.try_binary(&Array::from_slice(&cl, &[b], dev)?, BinaryOp::Div)?;
            let l1_w = log1mexp_neg_f32(&aw)?;
            let l1_l = log1mexp_neg_f32(&al)?;
            let log_odds = al.try_binary(&aw, BinaryOp::Sub)?.try_binary(&l1_l.try_binary(&l1_w, BinaryOp::Sub)?, BinaryOp::Add)?;
            let pref = log_sigmoid_f32(&log_odds)?.try_binary(&s(cfg.lambda)?, BinaryOp::Mul)?;
            let ell = aw.try_binary(&pref, BinaryOp::Sub)?;
            let rw = aw.try_neg()?.try_binary(&l1_w, BinaryOp::Sub)?;
            let rl = al.try_neg()?.try_binary(&l1_l, BinaryOp::Sub)?;
            (ell, rw, rl)
        }
    };
    ObjectiveTerms::from_pair_losses(ell, r_w, r_l)
}

/// Pair-mean preference loss (`F32 []`) over `batch` (`docs/FP_CONTRACT_DPO.md` §3).
/// Pass `Some((&ref_nll_w, &ref_nll_l))` for DPO and APO-Down and `None` for other modes.
/// Token-weighted loss consumes a batch built with `PreferenceBatch::new_weighted`.
/// The trainer checks finite operands before applying an update.
pub fn preference_batch_loss(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    cfg: &DpoConfig,
    ref_nlls: Option<(&Array, &Array)>,
) -> Result<Array> {
    let sum = preference_loss_terms(model, batch, cfg, ref_nlls, None)?.loss;
    let inv = reference::ops::div(1.0, batch.len() as f32);
    sum.try_binary(&Array::scalar(inv, model.device)?, BinaryOp::Mul)
}
