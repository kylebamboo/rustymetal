//! Unified Multi-Token Prediction (MTP) drafting abstraction shared across architectures
//! (Qwen4, DeepSeek2 / GLM-4.7 / GLM-5 MLA, and Glm5Next hybrid KDA+DSA).
//!
//! Verification always runs through the main decoder's sampler chain + committed
//! [`crate::grammar::GrammarSession`], so speculative drafting is strictly `0-ULP` lossless
//! regardless of draft depth `K` or model architecture.

pub(crate) mod cascade;
mod generate;
mod policy;
mod weights;

pub(crate) use weights::{ffn as ffn_arrays, glm5_trunk_arrays, head_arrays, lin as lin_arrays, norm as norm_arrays, proj as proj_arrays, query as query_arrays};

pub use cascade::CascadeMeta;
pub use policy::{DraftPolicy, MTP_REPROBE_INTERVAL, MtpRequestStats, adaptive_single_mtp_k};

use crate::deepseek2::{DEEPSEEK2_MTP_DEFAULT_K, DeepSeek2MtpHead, DeepSeek2MtpState};
use crate::glm5::{GLM5_MTP_DEFAULT_K, Glm5MtpHead, Glm5MtpState};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, VocabByteTrie};
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::qwen4::{QWEN4_MTP_DEFAULT_K, Qwen4MtpHead, Qwen4MtpState};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain_f32_in_place};
use crate::{Array, BinaryOp, Device, Dtype, Error, Result};

/// Maximum chained MTP draft depth across architectures (`M = K + 1 <= 4` fits `t1_gguf_qmv_m4`).
pub const MTP_MAX_DEFAULT_K: usize = 3;

/// Coupled stochastic sampling context for MTP drafting: when `params.temperature > 0.0`, MTP
/// samples each draft token with the **exact same Philox key** (`Key::new(seed).fold_in(step)`)
/// that the target verifier uses, matching target draws under common random numbers while keeping
/// exact-match verification strictly `0-ULP` lossless.
pub struct DraftSampling<'a> {
    pub params: &'a SamplerChainParams,
    pub state: &'a SamplerState,
    pub seed: u64,
    pub base_step: usize,
}

pub(crate) enum PickedDraft {
    Token(u32),
    DeadEnd,
}

fn sample_draft_row(
    row: &mut [f32],
    ds: &DraftSampling<'_>,
    local_state: &mut SamplerState,
    draft_offset: usize,
) -> Result<u32> {
    let step = ds.base_step.saturating_add(draft_offset);
    let s32 = u32::try_from(step)
        .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = Key::new(ds.seed).fold_in(s32);
    sample_chain_f32_in_place(row, ds.params, local_state, key)
}

pub(crate) fn note_forced_token(
    ds: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    tok: u32,
) {
    if let (Some(ds), Some(st)) = (ds, local_state.as_mut()) {
        if ds.params.mirostat == 2 {
            st.mirostat_mu = reference::ops::add(
                st.mirostat_mu,
                reference::ops::mul(ds.params.mirostat_eta, ds.params.mirostat_tau),
            );
        }
        st.accept(tok);
    }
}

/// Top-1 probability of one F32 logit row: `exp(max(x) - logsumexp(x))`.
///
/// Same graph as the external drafter (`serve/spec/draft.rs`): cast to F32, `max` and
/// `logsumexp` over the row (`docs/FP_CONTRACT.md`), subtract, then `exp`. An all-`-inf`
/// row, a row containing `+inf`, and a row containing NaN yield NaN. NaN does not compare
/// below `p_min`, so those rows do not end the draft.
pub(crate) fn draft_top_prob(logits_row: &[f32]) -> Result<f32> {
    if logits_row.is_empty() {
        return Err(Error::InvalidArgument("MTP draft_top_prob expects a non-empty logit row".into()));
    }
    let row = Array::from_slice(logits_row, &[1, logits_row.len()], Device::Cpu)?;
    let lf = row.try_astype(Dtype::F32)?;
    let mx = lf.try_max(-1)?.try_reshape(&[1])?;
    let lse = lf.try_logsumexp(-1)?.try_reshape(&[1])?;
    let p = mx.try_binary(&lse, BinaryOp::Sub)?.try_exp()?;
    let v = p.to_vec()?;
    if let [value] = v.as_slice() {
        Ok(*value)
    } else {
        Err(Error::Internal("MTP draft_top_prob produced no scalar".into()))
    }
}

/// Stop before appending a logit-backed token whose top-1 probability is below `p_min`.
///
/// `p_min <= 0` is off, so the token is kept and the probability path is not consulted.
/// `p_top == None` is a grammar-forced token (it has no logits) and is kept. The
/// comparison is strict: a probability equal to `p_min` stays.
pub(crate) fn below_mtp_p_min(p_min: f32, p_top: Option<f32>) -> bool {
    p_min > 0.0 && p_top.is_some_and(|p| p < p_min)
}

/// `None` when `p_min <= 0` (the probability path stays off). Otherwise `draft_top_prob`
/// of the raw logit row. `logits` must already be one row (`[V]`, `[1, V]`, or `[1, 1, V]`).
fn logit_row_top_prob(logits: &Array, p_min: f32) -> Result<Option<f32>> {
    if p_min <= 0.0 {
        return Ok(None);
    }
    let shape = logits.shape();
    let Some((&vocab, prefix)) = shape.split_last() else {
        return Err(Error::InvalidArgument("MTP draft logits have no rank".into()));
    };
    if vocab == 0 || prefix.iter().any(|&d| d != 1) {
        return Err(Error::InvalidArgument(format!("MTP draft_top_prob expects one logit row, got {shape:?}")));
    }
    draft_top_prob(&logits.to_vec()?).map(Some)
}

/// Pick one draft token from `logits` (greedy argmax, grammar-masked argmax/sample, or coupled
/// Philox stochastic sample) while evaluating `state_arrays` and `cur_h` in one `eval_single_cb`.
///
/// The second value is the raw pre-mask top-1 probability when `p_min > 0` and this token was
/// drawn from logits. Grammar-forced tokens and `p_min <= 0` return `None` without reading it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_draft_token_with_arrays(
    state_arrays: Vec<&Array>,
    cur_h: &Array,
    logits: &Array,
    grammar: &mut Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    sampling: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    draft_offset: usize,
    p_min: f32,
) -> Result<(PickedDraft, Option<f32>)> {
    let stochastic = sampling.filter(|s| s.params.temperature > 0.0);
    if let Some((probe, trie)) = grammar.as_mut() {
        let vocab = *logits
            .shape()
            .last()
            .ok_or_else(|| Error::InvalidArgument("MTP draft logits expects >= 1-D".into()))?;
        match probe.prepare_draft_mask(vocab, trie) {
            Ok(DraftMaskPlan::Forced(only_tok)) => {
                let mut roots = state_arrays;
                roots.push(cur_h);
                crate::eval::eval_single_cb(&roots)?;
                note_forced_token(stochastic, local_state, only_tok);
                return Ok((PickedDraft::Token(only_tok), None));
            }
            Ok(DraftMaskPlan::Multiple) => {
                let greedy_arg = if stochastic.is_some() && local_state.is_some() { None } else { Some(logits.try_argmax(-1)?) };
                let mut roots = state_arrays;
                roots.push(cur_h);
                roots.push(logits);
                if let Some(ref arg) = greedy_arg {
                    roots.push(arg);
                }
                crate::eval::eval_single_cb(&roots)?;
                // Raw row, before the grammar mask copies allowed logits into the probe buffer.
                let p_top = logit_row_top_prob(logits, p_min)?;
                let tok = if let (Some(ds), Some(st)) = (stochastic, local_state.as_mut()) {
                    let row = probe.masked_row_evaluated(logits)?;
                    let t = sample_draft_row(row, ds, st, draft_offset)?;
                    st.accept(t);
                    t
                } else {
                    let am = greedy_arg.as_ref().ok_or_else(|| Error::Internal("missing draft argmax".into()))?;
                    let top1 = am.to_bits()?.first().copied().ok_or_else(|| Error::Internal("empty draft argmax".into()))?;
                    if probe.is_token_allowed(top1) { top1 } else { probe.masked_argmax_evaluated(logits)? }
                };
                return Ok((PickedDraft::Token(tok), p_top));
            }
            Ok(DraftMaskPlan::Dormant) => {}
            Err(_) => {
                let mut roots = state_arrays;
                roots.push(cur_h);
                crate::eval::eval_single_cb(&roots)?;
                return Ok((PickedDraft::DeadEnd, None));
            }
        }
    }
    if let (Some(ds), Some(st)) = (stochastic, local_state.as_mut()) {
        let step = ds.base_step.saturating_add(draft_offset);
        let s32 = u32::try_from(step)
            .map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
        let key = Key::new(ds.seed).fold_in(s32);
        let v = *logits.shape().last().unwrap_or(&0);
        if ds.params.is_basic()
            && logits.device() == crate::Device::Gpu
            && v > 0
            && v <= kernels::MAX_ROW
        {
            let sp = crate::random::SamplingParams {
                temperature: ds.params.temperature,
                top_k: ds.params.top_k,
                top_p: ds.params.top_p,
            };
            let sampled = crate::random::sample(logits, &sp, key)?;
            let mut roots = state_arrays;
            roots.push(cur_h);
            roots.push(&sampled);
            crate::eval::eval_single_cb(&roots)?;
            let t = sampled.to_bits()?[0];
            st.accept(t);
            return Ok((PickedDraft::Token(t), logit_row_top_prob(logits, p_min)?));
        }
        let mut roots = state_arrays;
        roots.push(cur_h);
        roots.push(logits);
        crate::eval::eval_single_cb(&roots)?;
        let p_top = logit_row_top_prob(logits, p_min)?;
        let mut row = logits.to_vec()?;
        let t = sample_draft_row(&mut row, ds, st, draft_offset)?;
        st.accept(t);
        return Ok((PickedDraft::Token(t), p_top));
    }
    let arg = logits.try_argmax(-1)?;
    let mut roots = state_arrays;
    roots.push(cur_h);
    roots.push(&arg);
    crate::eval::eval_single_cb(&roots)?;
    let p_top = logit_row_top_prob(logits, p_min)?;
    Ok((PickedDraft::Token(arg.to_bits()?[0]), p_top))
}

/// Architecture-tagged MTP cache state stored per serving slot, in `RadixPrefixCache`, and on disk.
#[derive(Clone)]
pub enum MtpState {
    Qwen4(Qwen4MtpState),
    DeepSeek2(DeepSeek2MtpState),
    Glm5(Glm5MtpState),
}

impl MtpState {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Qwen4(s) => s.len(),
            Self::DeepSeek2(s) => s.len(),
            Self::Glm5(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        match self {
            Self::Qwen4(s) => s.clear(),
            Self::DeepSeek2(s) => s.clear(),
            Self::Glm5(s) => s.clear(),
        }
    }

    pub fn truncate(&mut self, keep: usize) {
        match self {
            Self::Qwen4(s) => s.truncate(keep),
            Self::DeepSeek2(s) => s.truncate(keep),
            Self::Glm5(s) => s.truncate(keep),
        }
    }

    /// Number of sequential MTP blocks (`nextn_predict_layers`).
    pub fn num_blocks(&self) -> usize {
        match self {
            Self::Qwen4(_) => 1,
            Self::DeepSeek2(s) => s.num_blocks(),
            Self::Glm5(s) => s.num_blocks(),
        }
    }

    /// Rows held by each MTP block.
    pub fn block_lens(&self) -> Vec<usize> {
        match self {
            Self::Qwen4(s) => vec![s.len()],
            Self::DeepSeek2(s) => s.block_lens().to_vec(),
            Self::Glm5(s) => s.block_lens().to_vec(),
        }
    }

    /// Whether a rewind dropped the deep blocks' carried hidden rows (only block 0 drafts until
    /// [`Self::rewind_for_rebuild`] and a re-run of the verified tail restore them).
    pub fn needs_rebuild(&self) -> bool {
        match self {
            Self::Qwen4(_) => false,
            Self::DeepSeek2(s) => s.needs_rebuild(),
            Self::Glm5(s) => s.needs_rebuild(),
        }
    }

    /// Cut every block back to `start` rows so the verified tail from position `start` can be
    /// re-populated from fresh main-model hidden states. `false` (state unchanged) when block 0
    /// holds fewer than `start` rows.
    pub fn rewind_for_rebuild(&mut self, start: usize) -> bool {
        match self {
            Self::Qwen4(s) => {
                let ok = s.len() >= start;
                if ok {
                    s.truncate(start);
                }
                ok
            }
            Self::DeepSeek2(s) => s.rewind_for_rebuild(start),
            Self::Glm5(s) => s.rewind_for_rebuild(start),
        }
    }

    pub fn arrays(&self) -> Vec<&Array> {
        match self {
            Self::Qwen4(s) => s.arrays(),
            Self::DeepSeek2(s) => s.arrays(),
            Self::Glm5(s) => s.arrays(),
        }
    }

    /// Bytes of the distinct buffers held by the state and `last_h` not yet in `seen`.
    pub(crate) fn add_unique_bytes(&self, last_h: Option<&Array>, seen: &mut std::collections::HashSet<usize>) -> usize {
        let mut total = 0usize;
        for a in self.arrays().into_iter().chain(last_h) {
            if let Some(s) = a.storage()
                && seen.insert(std::sync::Arc::as_ptr(&s) as usize)
            {
                total = total.saturating_add(s.buffer().len());
            }
        }
        total
    }


    pub(crate) fn section_name(&self) -> &'static str {
        match self {
            Self::Qwen4(_) => "mtp",
            Self::DeepSeek2(_) => "mtp_ds2",
            Self::Glm5(_) => "mtp_glm5",
        }
    }

    pub(crate) fn write_state<W: std::io::Write>(
        &self,
        w: &mut crate::kvcache::persist::StateWriter<W>,
    ) -> Result<()> {
        match self {
            Self::Qwen4(s) => s.write_state(w),
            Self::DeepSeek2(s) => s.write_state(w),
            Self::Glm5(s) => s.write_state(w),
        }
    }

    pub(crate) fn read_state<R: std::io::Read>(
        section: &str,
        config: KvCacheConfig,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        match section {
            "mtp" => Ok(Self::Qwen4(Qwen4MtpState::read_state(config, r, device)?)),
            "mtp_ds2" => Ok(Self::DeepSeek2(DeepSeek2MtpState::read_state(config, r, device)?)),
            "mtp_glm5" => Ok(Self::Glm5(Glm5MtpState::read_state(config, r, device)?)),
            other => Err(Error::Format(format!("unsupported MTP state section {other:?}"))),
        }
    }

    pub(crate) fn as_qwen4_mut(&mut self) -> Option<&mut Qwen4MtpState> {
        match self {
            Self::Qwen4(s) => Some(s),
            _ => None,
        }
    }
}

/// Borrowed handle to whichever model-specific MTP head is loaded on a [`LlamaModel`].
#[derive(Clone, Copy)]
pub enum MtpHeadRef<'a> {
    Qwen4(&'a Qwen4MtpHead),
    DeepSeek2(&'a DeepSeek2MtpHead),
    Glm5(&'a Glm5MtpHead),
}

impl<'a> MtpHeadRef<'a> {
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen4(_) => "Qwen4 MTP",
            Self::DeepSeek2(_) => "DeepSeek2 MTP",
            Self::Glm5(_) => "GLM-5 MTP",
        }
    }

    pub fn default_k(self) -> usize {
        match self {
            Self::Qwen4(_) => QWEN4_MTP_DEFAULT_K,
            Self::DeepSeek2(_) => DEEPSEEK2_MTP_DEFAULT_K,
            Self::Glm5(_) => GLM5_MTP_DEFAULT_K,
        }
    }

    pub fn max_k(self) -> usize {
        match self {
            Self::Qwen4(_) => QWEN4_MTP_DEFAULT_K,
            Self::DeepSeek2(h) => h.blocks.len().max(DEEPSEEK2_MTP_DEFAULT_K),
            Self::Glm5(h) => h.blocks.len().max(GLM5_MTP_DEFAULT_K),
        }
    }

    pub fn new_state(self, config: KvCacheConfig) -> MtpState {
        match self {
            Self::Qwen4(_) => MtpState::Qwen4(Qwen4MtpState::new(config)),
            Self::DeepSeek2(h) => MtpState::DeepSeek2(h.new_state(config)),
            Self::Glm5(h) => MtpState::Glm5(h.new_state(config)),
        }
    }

    pub fn as_qwen4(self) -> Option<&'a Qwen4MtpHead> {
        match self {
            Self::Qwen4(h) => Some(h),
            _ => None,
        }
    }

    pub fn advance_prefill_chunk(
        self,
        model: &LlamaModel,
        prev_last_h: Option<&Array>,
        chunk_h: &Array,
        chunk_tokens: &[u32],
        state: &mut MtpState,
    ) -> Result<Array> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            (Self::Glm5(h), MtpState::Glm5(s)) => {
                h.advance_prefill_chunk(model, prev_last_h, chunk_h, chunk_tokens, s)
            }
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_grammar(
        self,
        model: &LlamaModel,
        prev_h: &Array,
        verified_tok: u32,
        state: &mut MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        p_min: f32,
    ) -> Result<Vec<u32>> {
        self.propose_draft_with_sampling(
            model,
            prev_h,
            verified_tok,
            state,
            stop_ids,
            max_draft,
            grammar,
            None,
            p_min,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_with_sampling(
        self,
        model: &LlamaModel,
        prev_h: &Array,
        verified_tok: u32,
        state: &mut MtpState,
        stop_ids: &[u32],
        max_draft: usize,
        grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
        p_min: f32,
    ) -> Result<Vec<u32>> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
                p_min,
            ),
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
                p_min,
            ),
            (Self::Glm5(h), MtpState::Glm5(s)) => h.propose_draft_with_sampling(
                model,
                prev_h,
                verified_tok,
                s,
                stop_ids,
                max_draft,
                grammar,
                sampling,
                p_min,
            ),
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    pub fn populate_state_only(
        self,
        model: &LlamaModel,
        h_seq: &Array,
        next_tokens: &[u32],
        state: &mut MtpState,
    ) -> Result<()> {
        match (self, state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            (Self::DeepSeek2(h), MtpState::DeepSeek2(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            (Self::Glm5(h), MtpState::Glm5(s)) => {
                h.populate_state_only(model, h_seq, next_tokens, s)
            }
            _ => Err(Error::Internal("MtpHeadRef / MtpState architecture mismatch".into())),
        }
    }

    /// Unified `0-ULP` lossless MTP speculative generation loop for any supported MTP head.
    ///
    /// Returns `(generated_tokens, accepted_draft_tokens, proposed_draft_tokens)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler_in(
        self,
        model: &LlamaModel,
        cache: &mut KvCache,
        mtp_state: &mut MtpState,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        params: &SamplerChainParams,
        sampler_state: &mut SamplerState,
        seed_key: Key,
        draft_k: usize,
        on_token: &mut impl FnMut(u32),
    ) -> Result<(Vec<u32>, usize, usize)> {
        match (self, mtp_state) {
            (Self::Qwen4(h), MtpState::Qwen4(s)) => h.generate_with_sampler_in(
                model,
                cache,
                s,
                prompt,
                max_new,
                stop_ids,
                params,
                sampler_state,
                seed_key,
                draft_k,
                on_token,
            ),
            (head, state) => head.generate_generic_with_sampler_in(
                model,
                cache,
                state,
                prompt,
                max_new,
                stop_ids,
                params,
                sampler_state,
                seed_key,
                draft_k,
                on_token,
            ),
        }
    }
}

/// Shared prefill-chunk advance: with `prev_last_h` (the hidden at the position before the chunk)
/// every chunk position is populated; without it (first chunk) the first position has no
/// predecessor and the chunk's own first `T - 1` hidden rows are used. Returns the last hidden row.
pub(crate) fn advance_prefill_with(
    prev_last_h: Option<&Array>,
    chunk_h: &Array,
    chunk_tokens: &[u32],
    mut populate: impl FnMut(&Array, &[u32]) -> Result<()>,
) -> Result<Array> {
    let (b, t) = match chunk_h.shape() {
        &[b, t, _] | &[b, t, _, _] => (b, t),
        other => {
            return Err(Error::InvalidArgument(format!("MTP prefill chunk: unexpected hidden shape {other:?}")));
        }
    };
    if b != 1 || t == 0 || chunk_tokens.len() != t {
        return Err(Error::InvalidArgument(format!(
            "MTP prefill chunk mismatch: b={b}, t={t}, tokens={}",
            chunk_tokens.len()
        )));
    }
    match prev_last_h {
        None if t > 1 => populate(&chunk_h.try_slice(1, 0, t - 1)?, &chunk_tokens[1..])?,
        None => {}
        Some(prev) if t == 1 => populate(prev, chunk_tokens)?,
        Some(prev) => populate(&Array::try_concatenate(&[prev, &chunk_h.try_slice(1, 0, t - 1)?], 1)?, chunk_tokens)?,
    }
    chunk_h.try_slice(1, t - 1, t)?.try_contiguous()
}

impl LlamaModel {
    /// Borrowed handle to this model's Multi-Token Prediction (MTP) head, if loaded.
    pub fn mtp_head(&self) -> Option<MtpHeadRef<'_>> {
        if let Some(h) = self.qwen4.as_deref().and_then(|q| q.mtp.as_deref()) {
            return Some(MtpHeadRef::Qwen4(h));
        }
        if let Some(h) = self.deepseek2.as_deref().and_then(|d| d.mtp.as_deref()) {
            return Some(MtpHeadRef::DeepSeek2(h));
        }
        if let Some(h) = self.glm5.as_deref().and_then(|g| g.mtp.as_deref()) {
            return Some(MtpHeadRef::Glm5(h));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{below_mtp_p_min, draft_top_prob};
    use crate::Result;

    #[test]
    fn draft_top_prob_on_f32_rows_including_non_finite() -> Result<()> {
        let flat = draft_top_prob(&[0.0, 0.0, 0.0])?;
        let peaked = draft_top_prob(&[-8.0, -8.0, 0.0])?;
        // Three equal logits whose max is 0: `exp(0 - log(3))` from this graph.
        assert_eq!(flat.to_bits(), 1_051_372_203);
        assert_eq!(peaked.to_bits(), 1_065_341_968);
        assert!(peaked > flat && peaked < 1.0);
        // One finite logit among `-inf` is probability 1, and so is a lone finite logit.
        assert_eq!(draft_top_prob(&[f32::NEG_INFINITY, 1.5, f32::NEG_INFINITY])?, 1.0);
        assert_eq!(draft_top_prob(&[4.0])?, 1.0);
        assert!(draft_top_prob(&[f32::NEG_INFINITY, f32::NEG_INFINITY])?.is_nan());
        assert!(draft_top_prob(&[0.0, f32::NAN, 3.0])?.is_nan());
        assert!(draft_top_prob(&[f32::NAN])?.is_nan());
        assert!(draft_top_prob(&[f32::INFINITY, 0.0])?.is_nan());
        assert!(draft_top_prob(&[]).is_err());
        Ok(())
    }

    /// The propose loops stop through [`below_mtp_p_min`] before appending. `0.0` keeps every
    /// token; a later sub-threshold logit leaves the prefix already drawn.
    #[test]
    fn p_min_zero_matches_todays_draft_and_a_low_token_returns_the_prefix() {
        let steps = [(4u32, Some(0.9)), (5, Some(0.40)), (6, Some(0.10)), (7, Some(0.80))];
        let keep = |p_min: f32| {
            let mut draft = Vec::new();
            for &(tok, p_top) in &steps {
                if below_mtp_p_min(p_min, p_top) {
                    break;
                }
                draft.push(tok);
            }
            draft
        };
        assert_eq!(keep(0.0), vec![4, 5, 6, 7]);
        assert_eq!(keep(-0.0), vec![4, 5, 6, 7]);
        // 0.40 is not below 0.35; 0.10 is. The token equal to the cutoff stays.
        assert_eq!(keep(0.35), vec![4, 5]);
        assert_eq!(keep(0.40), vec![4, 5]);
        let forced = [(1u32, Some(0.80)), (2, None), (3, Some(0.05))];
        let mut draft = Vec::new();
        for &(tok, p_top) in &forced {
            if below_mtp_p_min(0.50, p_top) {
                break;
            }
            draft.push(tok);
        }
        assert_eq!(draft, vec![1, 2], "a grammar-forced token has no logits and stays");
        assert!(!below_mtp_p_min(0.35, Some(f32::NAN)));
        assert!(!below_mtp_p_min(1.0, None));
    }

    #[test]
    fn pick_draft_token_multiple_fast_path_matches_masked_argmax_bit_exact() -> Result<()> {
        use super::{PickedDraft, pick_draft_token_with_arrays};
        use crate::gguf::{ArrayValue, Header, Value};
        use crate::grammar::{GrammarActivation, GrammarSession, VocabByteTrie, compile_gbnf};
        use crate::{Array, Device, Dtype, eval::LOCAL_COMMAND_BUFFERS, tokenizer::Tokenizer};
        let mut toks: Vec<String> = std::iter::once("a".into()).chain((0..2048).map(|i| format!("a{i}"))).collect();
        toks.extend(["b".into(), "c".into(), "<|im_end|>".into()]);
        let (v, eos) = (toks.len(), (toks.len() - 1) as u32);
        let mut types = vec![1i32; v];
        types[v - 1] = 3;
        let meta = vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
        ];
        let tok = Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata: meta, tensors: vec![], data_start: 32 })?;
        let trie = VocabByteTrie::build(&tok, &[eos], v)?;
        let cur_h = Array::from_slice(&[1.0f32], &[1], Device::Gpu)?;
        for (gbnf, hit_i, miss_i, dense) in [(r#"root ::= "b" | "c""#, 2049usize, 5usize, false), (r#"root ::= "a" [0-9]*"#, 5, 2049, true)] {
            let mut sess = GrammarSession::new(&compile_gbnf(gbnf)?, GrammarActivation::OnAnswerStart, true, v)?;
            for (dt, hit, p_min) in [(Dtype::F32, true, 0.0f32), (Dtype::F32, true, 0.25), (Dtype::BF16, true, 0.0), (Dtype::F32, false, 0.0), (Dtype::BF16, false, 0.25)] {
                let mut raw = vec![-6.0f32; v];
                (raw[hit_i], raw[miss_i]) = if hit { (4.5, 1.0) } else { (2.0, 5.5) };
                let logits = Array::from_slice(&raw, &[1, v], Device::Gpu)?.try_astype(dt)?;
                let mut ref_probe = sess.draft_probe();
                ref_probe.prepare_draft_mask(v, &trie)?;
                let want_tok = ref_probe.masked_argmax_evaluated(&logits)?;
                let want_p = if p_min > 0.0 { Some(draft_top_prob(&logits.to_vec()?)?.to_bits()) } else { None };
                let fresh = Array::from_slice(&raw, &[1, v], Device::Gpu)?.try_astype(dt)?;
                let mut probe = sess.draft_probe();
                let cb0 = LOCAL_COMMAND_BUFFERS.with(|c| c.get());
                let (picked, p_top) = pick_draft_token_with_arrays(vec![], &cur_h, &fresh, &mut Some((&mut probe, &trie)), None, &mut None, 0, p_min)?;
                assert_eq!(LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - cb0, 1);
                assert!(matches!(picked, PickedDraft::Token(t) if t == want_tok));
                assert_eq!(p_top.map(f32::to_bits), want_p);
            }
            if dense {
                // Dense `[1, 1, V]` fails `masked_row_evaluated` on miss; succeeding on hit proves 0 CPU logit readback.
                for (hit, top_i) in [(true, 7usize), (false, 2049usize)] {
                    let mut raw = vec![-4.0f32; v];
                    raw[top_i] = 5.0;
                    let lg3 = Array::from_slice(&raw, &[1, 1, v], Device::Gpu)?;
                    let mut probe = sess.draft_probe();
                    let r = pick_draft_token_with_arrays(vec![], &cur_h, &lg3, &mut Some((&mut probe, &trie)), None, &mut None, 0, 0.0);
                    if hit { assert!(matches!(r?, (PickedDraft::Token(t), None) if t == top_i as u32)); } else { assert!(r.is_err()); }
                }
            }
        }
        Ok(())
    }
}
