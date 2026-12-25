//! Greedy timing and quality probes using the target model's native decode and inline MTP.

use rustymetal::kvcache::KvCacheConfig;
use rustymetal::mtp::{MtpHeadRef, MtpState, PrunedDraftHead};
use rustymetal::nn::{KvCache, LlamaModel};
use rustymetal::{Array, Error, Result};

pub(super) struct Slot {
    cache: KvCache,
    cursor: u32,
    mtp: Option<(MtpState, Array)>,
}

type ActiveSlot<'a> = (usize, (&'a mut Slot, &'a mut usize));

pub(super) struct Decoder<'a> {
    model: &'a LlamaModel,
    mtp: Option<(MtpHeadRef<'a>, usize)>,
    pruned: Option<&'a PrunedDraftHead>,
    #[cfg(test)]
    pub(super) widest_forward: std::cell::Cell<(usize, usize)>,
    #[cfg(test)]
    pub(super) widest_mtp_batch: std::cell::Cell<(usize, usize)>,
    #[cfg(test)]
    pub(super) verify_counts: std::cell::RefCell<Vec<(usize, usize, usize)>>,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(
        model: &'a LlamaModel,
        spec_k: usize,
        pruned: Option<&'a PrunedDraftHead>,
    ) -> Result<Self> {
        let mtp = if spec_k == 0 {
            None
        } else {
            let head = model.mtp_head().ok_or_else(|| {
                Error::InvalidArgument("tune: speculative arms require an inline MTP head".into())
            })?;
            Some((head, spec_k.min(head.max_k())))
        };
        Ok(Self {
            model,
            mtp,
            pruned,
            #[cfg(test)]
            widest_forward: std::cell::Cell::new((0, 0)),
            #[cfg(test)]
            widest_mtp_batch: std::cell::Cell::new((0, 0)),
            #[cfg(test)]
            verify_counts: std::cell::RefCell::new(Vec::new()),
        })
    }

    pub(super) fn prefill_slots(
        &self,
        prompt: &[u32],
        kv: KvCacheConfig,
        slots: usize,
    ) -> Result<Vec<Slot>> {
        (0..slots).map(|_| self.prefill(prompt, kv)).collect()
    }

    pub(super) fn prefill(&self, prompt: &[u32], kv: KvCacheConfig) -> Result<Slot> {
        if prompt.is_empty() {
            return Err(Error::InvalidArgument(
                "tune: prefill requires a nonempty prompt".into(),
            ));
        }
        let mut cache = self.model.new_cache_with(kv)?;
        let mut mtp = None;
        let cursor = if let Some((head, _)) = self.mtp {
            cache.set_mtp_capture(true);
            let mut state = head.new_state(*cache.config())?;
            let mut last_h = None;
            let mut cursor = None;
            // Keep MTP prefill activations bounded by the same chunk size as target prefill.
            let chunk = cache.config().chunk().unwrap_or(prompt.len().max(1));
            let mut chunks = prompt.chunks(chunk).peekable();
            while let Some(tokens) = chunks.next() {
                let logits = self.model.forward(tokens, &mut cache, true)?;
                let hidden = take_hidden(&mut cache)?;
                let tail = head.advance_prefill_chunk(
                    self.model,
                    last_h.as_ref(),
                    &hidden,
                    tokens,
                    &mut state,
                )?;
                let mut roots = state.arrays();
                roots.push(&tail);
                if chunks.peek().is_none() {
                    let picked = logits.try_argmax(-1)?;
                    roots.push(&picked);
                    rustymetal::eval(&roots)?;
                    cursor = picked.to_bits()?.first().copied();
                } else {
                    rustymetal::eval(&roots)?;
                }
                last_h = Some(tail);
            }
            let (Some(last_h), Some(cursor)) = (last_h, cursor) else {
                return Err(Error::Internal(
                    "tune: MTP prefill produced no cursor".into(),
                ));
            };
            mtp = Some((state, last_h));
            cursor
        } else {
            let logits = self.model.forward(prompt, &mut cache, true)?;
            last_token(&logits)?
        };
        Ok(Slot { cache, cursor, mtp })
    }

    pub(super) fn run(
        &self,
        slots: &mut [Slot],
        steps: usize,
        mut emit: impl FnMut(usize, u32),
    ) -> Result<()> {
        let mut remaining = vec![steps; slots.len()];
        let native_batch = self.model.supports_batch_decode();
        while remaining.iter().any(|&n| n != 0) {
            let mut active: Vec<_> = slots
                .iter_mut()
                .zip(&mut remaining)
                .enumerate()
                .filter(|(_, (_, left))| **left != 0)
                .collect();
            if native_batch {
                self.tick(&mut active, &mut emit)?;
            } else {
                for slot in &mut active {
                    self.tick(std::slice::from_mut(slot), &mut emit)?;
                }
            }
        }
        Ok(())
    }

    fn propose(&self, slots: &mut [ActiveSlot<'_>]) -> Result<Vec<Vec<u32>>> {
        if let Some((MtpHeadRef::Qwen4(head), k)) = self.mtp {
            let mut hidden = Vec::with_capacity(slots.len());
            let mut anchors = Vec::with_capacity(slots.len());
            let mut depths = Vec::with_capacity(slots.len());
            let mut states = Vec::with_capacity(slots.len());
            for (_, (slot, remaining)) in slots.iter_mut() {
                let Some((MtpState::Qwen4(state), last_h)) = slot.mtp.as_mut() else {
                    return Err(missing_mtp_state());
                };
                states.push(state);
                hidden.push(&*last_h);
                anchors.push(slot.cursor);
                depths.push(k.min(remaining.saturating_sub(1)));
            }
            let b = states.len();
            let drafts = head.propose_draft_batch_with_head(
                self.model,
                &hidden,
                &anchors,
                &mut states,
                &[],
                &depths,
                (0..b).map(|_| None).collect(),
                self.pruned,
                &vec![true; b],
            )?;
            #[cfg(test)]
            self.widest_mtp_batch.set((
                self.widest_mtp_batch
                    .get()
                    .0
                    .max(depths.iter().filter(|&&depth| depth > 0).count()),
                self.widest_mtp_batch.get().1,
            ));
            return Ok(anchors
                .into_iter()
                .zip(drafts)
                .map(|(anchor, draft)| std::iter::once(anchor).chain(draft).collect())
                .collect());
        }
        slots
            .iter_mut()
            .map(|(_, (slot, left))| {
                let mut input = vec![slot.cursor];
                if let Some((head, k)) = self.mtp {
                    let (state, last_h) = slot.mtp.as_mut().ok_or_else(missing_mtp_state)?;
                    let k = k.min(left.saturating_sub(1));
                    input.extend(head.propose_draft_with_sampling_and_head(
                        self.model,
                        last_h,
                        slot.cursor,
                        state,
                        &[],
                        k,
                        None,
                        None,
                        0.0,
                        self.pruned,
                    )?);
                }
                Ok(input)
            })
            .collect()
    }

    fn tick(&self, slots: &mut [ActiveSlot<'_>], emit: &mut impl FnMut(usize, u32)) -> Result<()> {
        let inputs = self.propose(slots)?;
        let spans: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let all_rows: Vec<_> = spans.iter().map(|span| span.len() > 1).collect();
        let mut caches: Vec<_> = slots
            .iter_mut()
            .map(|(_, (slot, _))| &mut slot.cache)
            .collect();
        let logits = self.model.forward_batch_tokens_selected(
            &spans,
            &mut caches,
            all_rows.iter().any(|&v| v),
            &all_rows,
        )?;
        let picked = argmax_rows(&logits)?;
        #[cfg(test)]
        self.widest_forward
            .set(self.widest_forward.get().max((spans.len(), picked.len())));
        let mut row = 0;
        let mut sync = Vec::new();
        for ((index, (slot, remaining)), input) in slots.iter_mut().zip(&inputs) {
            let next = picked.get(row..row + input.len()).ok_or_else(|| {
                Error::Internal("tune: target decode returned too few logits rows".into())
            })?;
            let accepted = input[1..]
                .iter()
                .zip(next)
                .take_while(|(draft, target)| draft == target)
                .count();
            if let Some((head, _)) = self.mtp {
                let (state, last_h) = slot.mtp.as_mut().ok_or_else(missing_mtp_state)?;
                #[cfg(test)]
                self.verify_counts.borrow_mut().push((
                    *index,
                    accepted,
                    input.len() - 1 - accepted,
                ));
                let hidden = take_hidden(&mut slot.cache)?;
                if input.len() > 1 {
                    if accepted + 1 < input.len() {
                        let keep = slot.cache.len() - (input.len() - 1 - accepted);
                        slot.cache.truncate_speculative_no_eval(keep)?;
                    } else {
                        slot.cache.clear_speculative();
                    }
                }
                // Drafting already committed the cursor in MTP state. Sync accepted drafts
                // from target hidden states and carry the last verified target row forward.
                if accepted > 0 {
                    let hc = hidden.try_slice(1, 0, accepted)?;
                    let tokens = &input[1..=accepted];
                    match state {
                        MtpState::Qwen4(state) => sync.push((state, hc, tokens)),
                        _ => head.populate_state_only(self.model, &hc, tokens, state)?,
                    }
                }
                *last_h = hidden.try_slice(1, accepted, accepted + 1)?.try_copy()?;
            }
            for &token in &input[..=accepted] {
                emit(*index, token);
            }
            slot.cursor = next[accepted];
            **remaining -= accepted + 1;
            row += input.len();
        }
        if let Some((MtpHeadRef::Qwen4(head), _)) = self.mtp
            && !sync.is_empty()
        {
            let mut states = Vec::with_capacity(sync.len());
            let mut hidden = Vec::with_capacity(sync.len());
            let mut tokens = Vec::with_capacity(sync.len());
            for (state, hc, accepted) in &mut sync {
                states.push(&mut **state);
                hidden.push(&*hc);
                tokens.push(*accepted);
            }
            head.populate_state_only_batch(self.model, &hidden, &tokens, &mut states)?;
            #[cfg(test)]
            self.widest_mtp_batch.set((
                self.widest_mtp_batch.get().0,
                self.widest_mtp_batch.get().1.max(states.len()),
            ));
        }
        // Match serve's lazy verification tail: the next tick consumes live slots' state.
        if self.mtp.is_some() {
            let mut roots = Vec::new();
            for (_, (slot, remaining)) in slots.iter() {
                if **remaining == 0 {
                    roots.extend(slot.cache.arrays());
                    let (state, last_h) = slot.mtp.as_ref().ok_or_else(missing_mtp_state)?;
                    roots.extend(state.arrays());
                    roots.push(last_h);
                }
            }
            if !roots.is_empty() {
                rustymetal::eval(&roots)?;
            }
        }
        Ok(())
    }
}

fn missing_mtp_state() -> Error {
    Error::Internal("tune: MTP slot missing matching draft state".into())
}

fn argmax_rows(logits: &Array) -> Result<Vec<u32>> {
    logits.try_argmax(-1)?.to_bits()
}

fn last_token(logits: &Array) -> Result<u32> {
    argmax_rows(logits)?
        .first()
        .copied()
        .ok_or_else(|| Error::Internal("tune: empty argmax output".into()))
}

fn take_hidden(cache: &mut KvCache) -> Result<Array> {
    cache
        .take_mtp_hidden()
        .ok_or_else(|| Error::Internal("tune: MTP forward missing captured hidden state".into()))
}
