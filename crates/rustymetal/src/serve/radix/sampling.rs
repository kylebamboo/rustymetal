//! Sampling shared by the contiguous and paged schedulers and their speculative verifiers.

use super::ActiveJob;
use crate::grammar::{GrammarSession, HostMaskStep, VocabByteTrie};
use crate::random::{Key, SamplerChainParams, SamplerState, sample_chain, sample_chain_f32_in_place};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};

impl ActiveJob {
    pub(in crate::serve) fn record_forced_run_token(&mut self) {
        if !self.has_pending_close() {
            advance_grammar_mirostat(&self.job.params, &mut self.sampler);
        }
        self.mtp_stats.forced_tokens += 1;
    }

    /// Draw the next token or consume the next forced close with the same emission path.
    pub(in crate::serve) fn select_token(
        &mut self, tok: &Tokenizer, trie: Option<&VocabByteTrie>, logits: &Array,
    ) -> Result<u32> {
        if self.has_pending_close() && let Some(&id) = self.forced_run(trie, 1)?.first() {
            return Ok(id);
        }
        if let Some(gs) = self.grammar_session.as_mut() {
            gs.update_channel_gate(self.decoder.answer_preamble_allowlist(tok), &self.emitted_answer);
        }
        self.sample_one(logits, trie)
    }

    pub(in crate::serve) fn sample_one(&mut self, logits: &Array, trie: Option<&VocabByteTrie>) -> Result<u32> {
        let bans = self.loop_guard.as_ref().map_or(&[][..], |g| g.ban_open_ids());
        let grammar = self.grammar_session.as_mut().zip(trie);
        sample_one(
            logits, &self.job.params, &mut self.sampler, grammar, self.job.seed, self.completion_tokens,
            &mut self.job.ext, bans,
        )
    }
}

#[cfg(test)]
type SampleTraceEntry = (Vec<u32>, u32);

#[cfg(test)]
thread_local! {
    static SAMPLE_TRACE: std::cell::RefCell<Option<Vec<SampleTraceEntry>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(in crate::serve) fn capture_sample_trace<T>(run: impl FnOnce() -> T) -> (T, Vec<SampleTraceEntry>) {
    let previous = SAMPLE_TRACE.replace(Some(Vec::new()));
    let result = run();
    (result, SAMPLE_TRACE.replace(previous).unwrap_or_default())
}

#[cfg(test)]
pub(in crate::serve) fn capture_sample_logits<T>(run: impl FnOnce() -> T) -> (T, Vec<Vec<u32>>) {
    let (result, samples) = capture_sample_trace(run);
    (result, samples.into_iter().map(|(bits, _)| bits).collect())
}

#[allow(clippy::too_many_arguments)]
fn sample_one(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    seed: u64,
    step: usize,
    ext: &mut crate::serve::logprobs::SampleExt,
    bans: &[u32],
) -> Result<u32> {
    #[cfg(test)]
    let trace = SAMPLE_TRACE.with(|rows| rows.borrow().is_some().then(|| logits.to_bits()).transpose())?;
    #[cfg(test)]
    let observed = crate::serve::http_audio_exact::observe_logits(logits)?;
    let s32 = u32::try_from(step).map_err(|_| Error::Unsupported("more than 2^32 sampled tokens".into()))?;
    let key = Key::new(seed).fold_in(s32);
    let biased = ext.biased(logits)?;
    let logits = biased.as_ref().unwrap_or(logits);
    let tok = sample_core(logits, params, sampler, grammar, key, ext, bans)?;
    if bans.contains(&tok) {
        return Err(exhausted_answer());
    }
    #[cfg(test)]
    if let Some(bits) = trace {
        SAMPLE_TRACE.with_borrow_mut(|rows| {
            if let Some(rows) = rows { rows.push((bits, tok)); }
        });
    }
    #[cfg(test)]
    crate::serve::http_audio_exact::observe_sample(observed, tok);
    ext.record(tok);
    Ok(tok)
}

fn sample_core(
    logits: &Array,
    params: &SamplerChainParams,
    sampler: &mut SamplerState,
    grammar: Option<(&mut GrammarSession, &VocabByteTrie)>,
    key: Key,
    ext: &mut crate::serve::logprobs::SampleExt,
    bans: &[u32],
) -> Result<u32> {
    if let Some((gs, trie)) = grammar {
        let vocab = logits.size();
        let mut need_dense = false;
        let mut step = gs.mask_evaluated_row(logits, trie)?;
        match &mut step {
            HostMaskStep::Forced(id) if bans.contains(id) => {
                return Err(Error::InvalidArgument("grammar requires a suppressed thought opener".into()));
            }
            HostMaskStep::Masked(row) => mask_thought_openers(row, bans),
            HostMaskStep::Sparse(pairs) if !bans.is_empty() => {
                for (id, value) in pairs.iter_mut() {
                    if bans.contains(id) { *value = f32::NEG_INFINITY; }
                }
            }
            _ => {}
        }
        ext.capture_mask(&step);
        match step {
            HostMaskStep::Forced(only_tok) => {
                if !bans.is_empty() {
                    let index = only_tok as usize;
                    let selected = logits.try_slice(-1, index, index + 1)?.to_vec()?;
                    if selected == [f32::NEG_INFINITY] {
                        return Err(exhausted_answer());
                    }
                }
                advance_grammar_mirostat(params, sampler);
                return Ok(only_tok);
            }
            HostMaskStep::Sparse(pairs) => {
                if !bans.is_empty() && pairs.iter().all(|&(_, v)| v == f32::NEG_INFINITY) {
                    return Err(exhausted_answer());
                }
                if let Some(tok) = reference::sampler::sample_token_sparse(pairs, vocab, params, sampler, key.0)
                    .map_err(Error::InvalidArgument)?
                {
                    return Ok(tok);
                }
                need_dense = true;
            }
            HostMaskStep::Masked(row) => {
                if !bans.is_empty() && row.iter().all(|&v| v == f32::NEG_INFINITY) {
                    return Err(exhausted_answer());
                }
                return sample_chain_f32_in_place(row, params, sampler, key);
            }
            HostMaskStep::Dormant => {}
        }
        if need_dense {
            return sample_chain_f32_in_place(gs.materialize_sparse_into_dense(vocab), params, sampler, key);
        }
    }
    let suppressed = suppress_thought_openers(logits, bans)?;
    let logits = if let Some(row) = suppressed.as_ref() {
        if row.try_max(-1)?.to_vec()? == [f32::NEG_INFINITY] {
            return Err(exhausted_answer());
        }
        row
    } else {
        logits
    };
    ext.capture_logits(logits)?;
    sample_chain(logits, params, sampler, key)
}

fn advance_grammar_mirostat(params: &SamplerChainParams, sampler: &mut SamplerState) {
    if params.mirostat == 2 {
        sampler.mirostat_mu = reference::ops::add(
            sampler.mirostat_mu,
            reference::ops::mul(params.mirostat_eta, params.mirostat_tau),
        );
    }
}

fn exhausted_answer() -> Error {
    Error::InvalidArgument("no token available after suppressing thought openers".into())
}

/// Use a bit-preserving slice write so basic GPU sampling can resume after the close.
pub(in crate::serve) fn suppress_thought_openers(logits: &Array, bans: &[u32]) -> Result<Option<Array>> {
    if bans.is_empty() { return Ok(None); }
    let shape = if logits.ndim() == 1 { &[1][..] } else { &[1, 1][..] };
    let masked = Array::from_slice(&[f32::NEG_INFINITY], shape, logits.device())?.try_astype(logits.dtype())?;
    let mut row = logits.clone();
    for &id in bans {
        if (id as usize) < logits.size() {
            row = Array::try_write_slice(&row, &masked, -1, id as usize)?;
        }
    }
    Ok(Some(row))
}

fn mask_thought_openers(row: &mut [f32], ids: &[u32]) {
    for &id in ids {
        if let Some(logit) = row.get_mut(id as usize) {
            *logit = f32::NEG_INFINITY;
        }
    }
}

#[cfg(test)]
mod tests;
