use super::SidecarDraftHead;
use super::model::vocabulary;
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::mtp::{
    DraftLogitsMode, DraftSampling, PickedDraft, below_mtp_p_min, pick_draft_token_prepared,
    prepare_draft_step,
};
use crate::nn::{KvCache, LlamaModel};
use crate::{Array, MatmulImpl, Result};

/// Per-request draft mixer state. The persistent ring contains only verified transitions.
pub struct SidecarState {
    cache: KvCache,
    next_target_position: Option<usize>,
}

impl Default for SidecarState {
    fn default() -> Self {
        Self {
            cache: SidecarDraftHead::new_cache(),
            next_target_position: None,
        }
    }
}

impl SidecarState {
    fn sync_position(&mut self, position: usize) {
        if self.next_target_position != Some(position) {
            self.cache = SidecarDraftHead::new_cache();
            self.next_target_position = Some(position);
        }
    }
}

impl SidecarDraftHead {
    /// Propose from the previous target hidden row and the target-sampled input token.
    /// The first transition is authoritative. Later transitions use predicted hidden
    /// rows and tokens and are discarded before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_k(
        &self,
        target: &LlamaModel,
        state: &mut SidecarState,
        position: usize,
        prev_hidden: &Array,
        sampled: u32,
        k: usize,
        p_min: f32,
        stop_ids: &[u32],
        mut grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
        sampling: Option<&DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        target.without_adapter_override(|| {
            state.sync_position(position);
            let mut hidden = self.forward(
                prev_hidden,
                &Self::embedding(target, &[sampled])?,
                Some(&mut state.cache),
            )?;
            let mut roots = state.cache.arrays();
            roots.push(&hidden);
            crate::eval(&roots)?;
            state.next_target_position = Some(position + 1);
            let accepted = state.cache.graph_undo();
            let result = (|| {
                let mut local = sampling.map(|s| s.state.clone());
                let mut out = Vec::with_capacity(k);
                for i in 0..k {
                    let (plan, mode) = prepare_draft_step(
                        vocabulary(target),
                        &mut grammar,
                        sampling,
                        self.shortlist.as_ref(),
                    );
                    let mut post = target.head_post();
                    let (logits, shortlist) = match mode {
                        DraftLogitsMode::Skip => (None, None),
                        DraftLogitsMode::Full => (
                            Some(post.apply(&target.try_head_linear()?.forward(&hidden)?)?),
                            None,
                        ),
                        DraftLogitsMode::Pruned(head) => {
                            post.vocab_slice = None;
                            (
                                Some(post.apply(&head.forward_with(&hidden, MatmulImpl::Exact)?)?),
                                Some(head),
                            )
                        }
                    };
                    let (token, p_top) = pick_draft_token_prepared(
                        state.cache.arrays(),
                        &hidden,
                        logits.as_ref(),
                        plan,
                        &mut grammar,
                        sampling,
                        &mut local,
                        i,
                        p_min,
                        shortlist,
                    )?;
                    let PickedDraft::Token(token) = token else {
                        break;
                    };
                    if stop_ids.contains(&token) || below_mtp_p_min(p_min, p_top) {
                        break;
                    }
                    out.push(token);
                    if i + 1 < k {
                        hidden = self.forward(
                            &hidden,
                            &Self::embedding(target, &[token])?,
                            Some(&mut state.cache),
                        )?;
                    }
                }
                Ok(out)
            })();
            state.cache.restore_graph_undo(accepted);
            result
        })
    }

    /// Bring the persistent draft ring through the accepted prefix using target hidden rows.
    pub fn advance_verified(
        &self,
        target: &LlamaModel,
        state: &mut SidecarState,
        base: usize,
        previous_rows: &Array,
        tokens: &[u32],
    ) -> Result<()> {
        let previous_rows = super::hidden_rows(previous_rows, target.config.hidden_size)?;
        target.without_adapter_override(|| {
            state.sync_position(base);
            for (i, &token) in tokens.iter().enumerate() {
                let hidden = self.forward(
                    &previous_rows.try_slice(0, i, i + 1)?,
                    &Self::embedding(target, &[token])?,
                    Some(&mut state.cache),
                )?;
                let mut roots = state.cache.arrays();
                roots.push(&hidden);
                crate::eval(&roots)?;
            }
            state.next_target_position = Some(base + tokens.len());
            Ok(())
        })
    }
}

/// Generate using the same target sampler and Philox step keys as ordinary generation.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    head: &SidecarDraftHead,
    model: &LlamaModel,
    cache: &mut KvCache,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    params: &crate::random::SamplerChainParams,
    sampler: &mut crate::random::SamplerState,
    seed: u64,
    depth: usize,
    p_min: f32,
    min_accept: f32,
    max_ctx: usize,
    mut emit: impl FnMut(u32),
) -> Result<(Vec<u32>, usize, usize)> {
    SidecarDraftHead::validate_target(model, cache.config())?;
    params.validate().map_err(crate::Error::InvalidArgument)?;
    head.check_adapter(model)?;
    cache.set_mtp_capture(true);
    let mut logits = model.forward(prompt, cache, true)?;
    let mut state = SidecarState::default();
    let mut stats = crate::mtp::MtpRequestStats::default();
    let mut out = Vec::new();
    let mut pending = None;
    while out.len() < max_new {
        let captured = cache.take_mtp_hidden()
            .map(|h| super::hidden_rows(&h, model.config.hidden_size))
            .transpose()?;
        let mut roots = cache.arrays();
        roots.push(&logits);
        roots.extend(captured.iter());
        crate::eval(&roots)?;
        let tip = if let Some(token) = pending.take() {
            token
        } else {
            let token = sample(&logits, params, sampler, seed, out.len())?;
            out.push(token);
            emit(token);
            if out.len() == max_new || stop.contains(&token) {
                break;
            }
            token
        };
        let base = cache.len();
        let cap = crate::mtp::bounded_depth_cap(depth, base, 1, max_ctx, 1)
            .min(max_new - out.len())
            .min(
                cache
                    .forward_chunk()
                    .map_or(usize::MAX, |c| c.saturating_sub(1)),
            );
        let k =
            stats.effective_depth_with_cap(cap, min_accept, crate::mtp::DEFAULT_MTP_DEPTH_FLOOR);
        let draft = if let Some(h) = captured {
            let n = h.shape()[0];
            let sampling = DraftSampling {
                params,
                state: sampler,
                seed,
                base_step: out.len(),
            };
            match head.propose_k(
                model,
                &mut state,
                base,
                &h.try_slice(0, n - 1, n)?,
                tip,
                k,
                p_min,
                stop,
                None,
                Some(&sampling),
            ) {
                Ok(draft) => draft,
                Err(err) => {
                    eprintln!(
                        "draft head: proposal failed; continuing with target decoding: {err}"
                    );
                    state = SidecarState::default();
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        if draft.is_empty() {
            stats.note_undrafted_token();
            logits = model.forward(&[tip], cache, true)?;
            continue;
        }

        let mut inputs = vec![tip];
        inputs.extend(&draft);
        let verify = cache.forward_speculative(model, &inputs)?;
        let rows = cache.take_mtp_hidden().ok_or_else(|| {
            crate::Error::Internal("draft head: verify missing target hidden rows".into())
        })?;
        let rows = super::hidden_rows(&rows, model.config.hidden_size)?;
        let mut roots = cache.arrays();
        roots.extend([&verify, &rows]);
        crate::eval(&roots)?;
        let mut fed = 0;
        let mut accepted = 0;
        let mut done = false;
        for (i, &drafted) in draft.iter().enumerate() {
            let token = sample(
                &verify.try_slice(0, i, i + 1)?,
                params,
                sampler,
                seed,
                out.len(),
            )?;
            out.push(token);
            emit(token);
            accepted += usize::from(token == drafted);
            done = out.len() == max_new || stop.contains(&token);
            if done || token != drafted {
                if !done {
                    pending = Some(token);
                }
                break;
            }
            fed += 1;
        }
        stats.record_step(draft.len(), accepted);
        if fed < draft.len() {
            cache.truncate_speculative(base + 1 + fed)?;
        } else {
            cache.clear_speculative();
        }
        if done {
            break;
        }
        head.advance_verified(model, &mut state, base + 1, &rows, &draft[..fed])?;
        let last = rows.try_slice(0, fed, fed + 1)?.try_copy()?;
        cache.set_mtp_hidden(last);
        logits = verify.try_slice(0, fed, fed + 1)?;
    }
    Ok((out, stats.accepted, stats.proposed))
}

fn sample(
    row: &Array,
    params: &crate::random::SamplerChainParams,
    sampler: &mut crate::random::SamplerState,
    seed: u64,
    position: usize,
) -> Result<u32> {
    let position = u32::try_from(position)
        .map_err(|_| crate::Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = crate::random::Key::new(seed).fold_in(position);
    let token = crate::random::sample_chain(row, params, sampler, key)?;
    sampler.accept(token);
    Ok(token)
}
