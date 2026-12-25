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

pub(super) struct Decoder<'a> {
    model: &'a LlamaModel,
    mtp: Option<(MtpHeadRef<'a>, usize)>,
    pruned: Option<&'a PrunedDraftHead>,
    #[cfg(test)]
    pub(super) widest_forward: std::cell::Cell<(usize, usize)>,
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

    fn prefill(&self, prompt: &[u32], kv: KvCacheConfig) -> Result<Slot> {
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

    fn tick(
        &self,
        slots: &mut [(usize, (&mut Slot, &mut usize))],
        emit: &mut impl FnMut(usize, u32),
    ) -> Result<()> {
        let inputs: Vec<Vec<u32>> = slots
            .iter_mut()
            .map(|(_, (slot, left))| {
                let mut input = vec![slot.cursor];
                if let (Some((head, k)), Some((state, last_h))) = (self.mtp, slot.mtp.as_mut()) {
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
            .collect::<Result<_>>()?;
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
        for ((index, (slot, remaining)), input) in slots.iter_mut().zip(&inputs) {
            let next = picked.get(row..row + input.len()).ok_or_else(|| {
                Error::Internal("tune: target decode returned too few logits rows".into())
            })?;
            let accepted = input[1..]
                .iter()
                .zip(next)
                .take_while(|(draft, target)| draft == target)
                .count();
            if let (Some((head, _)), Some((state, last_h))) = (self.mtp, slot.mtp.as_mut()) {
                let hidden = take_hidden(&mut slot.cache)?;
                if input.len() > 1 {
                    if accepted + 1 < input.len() {
                        let keep = slot.cache.len() - (input.len() - 1 - accepted);
                        slot.cache.truncate_speculative(keep)?;
                    } else {
                        slot.cache.clear_speculative();
                    }
                }
                // Drafting already committed the cursor in MTP state. Sync accepted drafts
                // from target hidden states and carry the last verified target row forward.
                if accepted > 0 {
                    head.populate_state_only(
                        self.model,
                        &hidden.try_slice(1, 0, accepted)?,
                        &input[1..=accepted],
                        state,
                    )?;
                }
                *last_h = hidden
                    .try_slice(1, accepted, accepted + 1)?
                    .try_contiguous()?;
                let mut roots = state.arrays();
                roots.push(last_h);
                rustymetal::eval(&roots)?;
            }
            for &token in &input[..=accepted] {
                emit(*index, token);
            }
            slot.cursor = next[accepted];
            **remaining -= accepted + 1;
            row += input.len();
        }
        Ok(())
    }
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
