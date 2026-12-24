//! Shared bookkeeping, verified-state population and draft chaining for sequential (DeepSeek-V3
//! style) MTP modules (`DeepSeek2` / GLM MLA and `Glm5Next` heads).
//!
//! Block `m` at position `i` reads `h^{m-1}_i` (the main model's hidden for `m = 0`, else block
//! `m - 1`'s output) and `embed(t_{i+m+1})`, and predicts `t_{i+m+2}`. With `L` verified MTP
//! positions on block 0, block `m` therefore holds exactly `max(L - m, 0)` rows, and its next row
//! needs block `m - 1`'s output at position `len_m`, which an earlier call produced: that row is
//! kept per block as the *carry*. A rewind that shortens a block drops its carry, after which only
//! block 0 is used (chained) until the deep blocks are rebuilt from verified hidden states
//! ([`CascadeMeta::rewind_for_rebuild`]) or the state is cleared.

use super::{
    DraftLogitsMode, DraftSampling, PickedDraft, PrunedDraftHead, below_mtp_p_min,
    note_forced_token, pick_draft_token_prepared, prepare_draft_step,
};
use crate::grammar::{GrammarDraftProbe, VocabByteTrie};
use crate::random::SamplerState;
use crate::{Array, Error, Result};

/// Per-block lengths and carried hidden rows of a sequential MTP state.
#[derive(Clone)]
pub struct CascadeMeta {
    /// Rows held by each block (`lens[0]` is the state's `len()`).
    pub(crate) lens: Vec<usize>,
    /// `carry[m]` (`m >= 1`): block `m - 1`'s output `[1, 1, D]` at position `lens[m]`, present
    /// whenever block `m - 1` holds more rows than block `m`.
    pub(crate) carry: Vec<Option<Array>>,
    /// `false` after a rewind dropped a carry: blocks `>= 1` are skipped until rebuilt.
    pub(crate) deep_valid: bool,
}

impl CascadeMeta {
    pub(crate) fn new(num_blocks: usize) -> Self {
        let n = num_blocks.max(1);
        Self { lens: vec![0; n], carry: vec![None; n], deep_valid: true }
    }

    pub(crate) fn num_blocks(&self) -> usize {
        self.lens.len()
    }

    /// Blocks used for populating and drafting (`1` while the deep blocks await a rebuild).
    pub(crate) fn active_blocks(&self) -> usize {
        if self.deep_valid { self.lens.len() } else { 1 }
    }

    pub(crate) fn clear(&mut self) {
        self.lens.fill(0);
        self.carry.fill(None);
        self.deep_valid = true;
    }

    /// Target lengths for `truncate(keep)`; marks the deep blocks invalid when one of them shrinks
    /// (its carry can no longer be recovered).
    pub(crate) fn truncate_targets(&mut self, keep: usize) -> Vec<usize> {
        let target: Vec<usize> =
            self.lens.iter().enumerate().map(|(m, &l)| l.min(keep.saturating_sub(m))).collect();
        if target.iter().zip(&self.lens).skip(1).any(|(t, l)| t != l) {
            self.deep_valid = false;
            self.carry.fill(None);
        }
        target
    }

    /// Prepare a rebuild from verified main-model hidden states starting at position `start`:
    /// every block is cut to `start` rows (no carries needed) when all of them hold at least that
    /// many. Returns the target lengths, or `None` when block 0 is too short. Deep blocks that are
    /// too short stay invalid (only block 0 is rebuilt).
    pub(crate) fn rebuild_targets(&mut self, start: usize) -> Option<Vec<usize>> {
        if self.lens.first().is_none_or(|&l| l < start) {
            return None;
        }
        let deep_ok = self.lens.iter().all(|&l| l >= start);
        let target: Vec<usize> = if deep_ok {
            vec![start; self.lens.len()]
        } else {
            self.lens.iter().enumerate().map(|(m, &l)| if m == 0 { start } else { l }).collect()
        };
        self.carry.fill(None);
        self.deep_valid = deep_ok;
        Some(target)
    }

    pub(crate) fn carries(&self) -> impl Iterator<Item = &Array> {
        self.carry.iter().flatten()
    }

    pub(crate) fn write_state<W: std::io::Write>(&self, w: &mut crate::kvcache::persist::StateWriter<W>) -> Result<()> {
        w.usize(usize::from(self.deep_valid))?;
        for c in &self.carry {
            w.array(c.as_ref(), None)?;
        }
        Ok(())
    }

    pub(crate) fn read_state<R: std::io::Read>(
        lens: Vec<usize>,
        r: &mut crate::kvcache::persist::StateReader<R>,
        device: crate::Device,
    ) -> Result<Self> {
        let deep_valid = r.usize()? != 0;
        let mut carry = Vec::with_capacity(lens.len());
        for _ in 0..lens.len() {
            carry.push(r.array(device)?);
        }
        Ok(Self { lens, carry, deep_valid })
    }
}

/// A sequential MTP state: its [`CascadeMeta`] plus per-block KV that can be cut back to given lengths.
pub(crate) trait CascadeKv {
    fn meta(&self) -> &CascadeMeta;
    fn meta_mut(&mut self) -> &mut CascadeMeta;
    /// Cut block `m`'s KV (and `meta().lens[m]`) back to `lens[m]` rows where it holds more.
    fn rewind_kv(&mut self, lens: &[usize]);
    /// KV arrays and carries (evaluation roots).
    fn arrays(&self) -> Vec<&Array>;
}

/// Run block `m` on `h: [1, T, (H_c,) D]` and `T` next tokens at the block's current length,
/// appending `T` rows; returns the block's normed output `[1, T, D]` and, when asked, logits `[T, V]`
/// (or `[T, K_sub]` under [`DraftLogitsMode::Pruned`]).
pub(crate) type RunBlock<'r, S> =
    dyn FnMut(&mut S, usize, &Array, &[u32], DraftLogitsMode<'_>) -> Result<(Array, Option<Array>)> + 'r;

/// Append verified positions: `h_seq` holds the main model's hidden states at positions
/// `p..p + T` (`p = lens[0]`), `next_tokens` the tokens `t_{p+1}..t_{p+T}`. Every active block
/// advances to `lens[0] - m` rows. Returns block 0's output and its logits (per `logits0`).
pub(crate) fn populate<S: CascadeKv>(
    run: &mut RunBlock<'_, S>,
    state: &mut S,
    h_seq: &Array,
    next_tokens: &[u32],
    logits0: DraftLogitsMode<'_>,
) -> Result<(Array, Option<Array>)> {
    let t = next_tokens.len();
    let p = state.meta().lens[0];
    let first = run(state, 0, h_seq, next_tokens, logits0)?;
    let (mut prev_out, mut prev_start, mut prev_rows) = (first.0.clone(), p, t);
    for m in 1..state.meta().active_blocks() {
        let start = state.meta().lens[m];
        let rows = (p + t).saturating_sub(m).saturating_sub(start);
        let mut out_m = None;
        if rows > 0 {
            let h_in = if start < prev_start {
                let carry = state.meta().carry[m].clone().filter(|_| start + 1 == prev_start).ok_or_else(|| {
                    Error::Internal(format!("MTP block {m}: missing carried hidden at position {start}"))
                })?;
                if rows == 1 {
                    carry
                } else {
                    Array::try_concatenate(&[&carry, &prev_out.try_slice(1, 0, rows - 1)?], 1)?
                }
            } else {
                let off = start - prev_start;
                prev_out.try_slice(1, off, off + rows)?
            };
            let tok_lo = (start + m).checked_sub(p).ok_or_else(|| {
                Error::Internal(format!("MTP block {m} lags block 0 by more than {m} rows"))
            })?;
            let toks = next_tokens.get(tok_lo..tok_lo + rows).ok_or_else(|| {
                Error::Internal(format!("MTP block {m}: token window {tok_lo}+{rows} beyond {t}"))
            })?;
            out_m = Some(run(state, m, &h_in, toks, DraftLogitsMode::Skip)?.0);
        }
        let new_len = state.meta().lens[m];
        if new_len >= prev_start && new_len < prev_start + prev_rows {
            let off = new_len - prev_start;
            state.meta_mut().carry[m] = Some(prev_out.try_slice(1, off, off + 1)?.try_contiguous()?);
        } else if rows > 0 {
            state.meta_mut().carry[m] = None;
        }
        match out_m {
            Some(o) => (prev_out, prev_start, prev_rows) = (o, start, rows),
            None => break,
        }
    }
    Ok(first)
}

/// Common draft-proposal inputs for [`propose`].
pub(crate) struct ProposeArgs<'a, 'g> {
    pub(crate) vocab_size: usize,
    pub(crate) h_last: &'a Array,
    pub(crate) verified_tok: u32,
    pub(crate) stop_ids: &'a [u32],
    pub(crate) max_draft: usize,
    pub(crate) grammar: Option<(&'a mut GrammarDraftProbe<'g>, &'a VocabByteTrie)>,
    pub(crate) sampling: Option<&'a DraftSampling<'a>>,
    /// `<= 0` leaves the draft unchanged. Above that, a logit whose top-1 probability is
    /// lower is not appended.
    pub(crate) p_min: f32,
    pub(crate) pruned_head: Option<&'a PrunedDraftHead>,
}

fn eval_state<S: CascadeKv>(state: &S, extra: &[&Array]) -> Result<()> {
    let mut roots = state.arrays();
    roots.extend_from_slice(extra);
    crate::eval(&roots)
}

/// Commit `verified_tok` at the anchor `h_last` (position `L - 1`) into every active block, then
/// propose up to `max_draft` tokens. Depth `d < active_blocks` runs block `d` over its pending
/// positions `len_d..L` (its carry plus block `d - 1`'s draft rows); deeper steps chain the last
/// active block on its own output. Temporary draft rows are rewound before returning.
pub(crate) fn propose<S: CascadeKv>(run: &mut RunBlock<'_, S>, state: &mut S, args: ProposeArgs<'_, '_>) -> Result<Vec<u32>> {
    let ProposeArgs {
        vocab_size,
        h_last,
        verified_tok,
        stop_ids,
        max_draft,
        mut grammar,
        sampling,
        p_min,
        pruned_head,
    } = args;
    let mut local_state = sampling.filter(|ds| ds.params.temperature > 0.0).map(|ds| {
        if ds.params.uses_history() || ds.params.mirostat == 2 {
            ds.state.clone()
        } else {
            SamplerState::new(ds.params, crate::random::DryBreakers::default(), &[])
        }
    });
    let mut draft = Vec::with_capacity(max_draft);
    let mut prefix_stopped = false;
    if max_draft > 0
        && let Some((probe, trie)) = grammar.as_mut()
        && let Ok(forced) = probe.peek_forced_run(trie, max_draft)
    {
        for ftok in forced {
            if stop_ids.contains(&ftok) || probe.accept_token(trie, ftok).is_err() {
                prefix_stopped = true;
                break;
            }
            note_forced_token(sampling, &mut local_state, ftok);
            draft.push(ftok);
        }
    }
    if max_draft == 0 || draft.len() >= max_draft || prefix_stopped {
        let (h0, _) = populate(run, state, h_last, &[verified_tok], DraftLogitsMode::Skip)?;
        eval_state(state, &[&h0])?;
        return Ok(draft);
    }

    let want_first = draft.is_empty();
    let (mask0, mode0) = if want_first {
        prepare_draft_step(vocab_size, &mut grammar, sampling, pruned_head)
    } else {
        (super::PreparedDraftMask::None, DraftLogitsMode::Skip)
    };
    let (h0, logits0) = populate(run, state, h_last, &[verified_tok], mode0)?;
    let verified = state.meta().clone();
    if want_first {
        let active_pruned = match mode0 {
            DraftLogitsMode::Pruned(ph) => Some(ph),
            _ => None,
        };
        let (picked, p_top) = pick_draft_token_prepared(
            state.arrays(),
            &h0,
            logits0.as_ref(),
            mask0,
            &mut grammar,
            sampling,
            &mut local_state,
            0,
            p_min,
            active_pruned,
        )?;
        let PickedDraft::Token(d1) = picked else { return Ok(draft) };
        if below_mtp_p_min(p_min, p_top)
            || stop_ids.contains(&d1)
            || grammar.as_mut().is_some_and(|(probe, trie)| probe.accept_token(trie, d1).is_err())
        {
            return Ok(draft);
        }
        draft.push(d1);
    } else {
        eval_state(state, &[&h0])?;
    }

    let res = chain(
        run,
        state,
        &verified,
        h0,
        &mut draft,
        vocab_size,
        stop_ids,
        max_draft,
        &mut grammar,
        sampling,
        &mut local_state,
        p_min,
        pruned_head,
    );
    let lens = verified.lens.clone();
    state.rewind_kv(&lens);
    *state.meta_mut() = verified;
    res.map(|()| draft)
}

#[allow(clippy::too_many_arguments)]
fn chain<S: CascadeKv>(
    run: &mut RunBlock<'_, S>,
    state: &mut S,
    verified: &CascadeMeta,
    h0: Array,
    draft: &mut Vec<u32>,
    vocab_size: usize,
    stop_ids: &[u32],
    max_draft: usize,
    grammar: &mut Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
    sampling: Option<&DraftSampling<'_>>,
    local_state: &mut Option<SamplerState>,
    p_min: f32,
    pruned_head: Option<&PrunedDraftHead>,
) -> Result<()> {
    let n_active = verified.active_blocks();
    let anchor = verified.lens[0];
    // Output rows of the previous depth (`None` for block 0, whose only row is the commit `h0`).
    let mut prev_rows: Option<Array> = None;
    let mut prev_last = h0;
    let mut depth = 1usize;
    let mut run_depth = |state: &mut S, d: usize, draft: &[u32], mode: DraftLogitsMode<'_>, prev_rows: &mut Option<Array>, prev_last: &mut Array| -> Result<Option<Array>> {
        let (out, logits) = if d < n_active {
            let pending = anchor - verified.lens[d];
            let mut parts: Vec<&Array> = verified.carry[d].iter().collect();
            if let Some(r) = prev_rows.as_ref() {
                parts.push(r);
            }
            let h_in = Array::try_concatenate(&parts, 1)?;
            if h_in.shape().get(1) != Some(&pending) || pending > d {
                return Err(Error::Internal(format!("MTP depth {d}: {pending} pending rows, input {:?}", h_in.shape())));
            }
            run(state, d, &h_in, &draft[d - pending..d], mode)?
        } else {
            run(state, n_active - 1, prev_last, &draft[d - 1..d], mode)?
        };
        let rows = out.shape()[1];
        *prev_last = out.try_slice(1, rows - 1, rows)?;
        let last_logits = logits.map(|l| l.try_slice(0, rows - 1, rows)).transpose()?;
        *prev_rows = Some(out);
        Ok(last_logits)
    };
    while draft.len() < max_draft {
        if let Some((probe, trie)) = grammar.as_mut()
            && let Ok(forced) = probe.peek_forced_run(trie, max_draft - draft.len())
            && !forced.is_empty()
        {
            for ftok in forced {
                if stop_ids.contains(&ftok) || probe.accept_token(trie, ftok).is_err() {
                    return Ok(());
                }
                note_forced_token(sampling, local_state, ftok);
                draft.push(ftok);
            }
            if draft.len() >= max_draft {
                return Ok(());
            }
        }
        while depth < draft.len() {
            run_depth(state, depth, draft, DraftLogitsMode::Skip, &mut prev_rows, &mut prev_last)?;
            depth += 1;
        }
        let (mask, mode) = prepare_draft_step(vocab_size, grammar, sampling, pruned_head);
        let logits = run_depth(state, depth, draft, mode, &mut prev_rows, &mut prev_last)?;
        depth += 1;
        let active_pruned = match mode {
            DraftLogitsMode::Pruned(ph) => Some(ph),
            _ => None,
        };
        let (picked, p_top) = pick_draft_token_prepared(
            state.arrays(),
            &prev_last,
            logits.as_ref(),
            mask,
            grammar,
            sampling,
            local_state,
            draft.len(),
            p_min,
            active_pruned,
        )?;
        let PickedDraft::Token(dk) = picked else { return Ok(()) };
        if below_mtp_p_min(p_min, p_top)
            || stop_ids.contains(&dk)
            || grammar.as_mut().is_some_and(|(probe, trie)| probe.accept_token(trie, dk).is_err())
        {
            return Ok(());
        }
        draft.push(dk);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, Device, Result};

    /// Minimal single-block [`CascadeKv`] that only tracks per-block lengths and the rewind calls.
    struct MockState {
        meta: CascadeMeta,
        rewinds: Vec<Vec<usize>>,
    }

    impl MockState {
        fn new(num_blocks: usize) -> Self {
            Self { meta: CascadeMeta::new(num_blocks), rewinds: Vec::new() }
        }
    }

    impl CascadeKv for MockState {
        fn meta(&self) -> &CascadeMeta {
            &self.meta
        }
        fn meta_mut(&mut self) -> &mut CascadeMeta {
            &mut self.meta
        }
        fn rewind_kv(&mut self, lens: &[usize]) {
            self.meta.lens.clone_from_slice(lens);
            self.rewinds.push(lens.to_vec());
        }
        fn arrays(&self) -> Vec<&Array> {
            Vec::new()
        }
    }

    /// A peaked `d1` (token 7) is pushed, then the flat `d2` row (`top-1 = 1/64`) is stopped at
    /// `p_min = 0.5` inside the chained step (mtp/cascade.rs:323). The returned draft is the
    /// prefix and the state is rewound to only the committed verified token.
    #[test]
    fn chained_step_stops_before_flat_token_and_rewinds() -> Result<()> {
        let (v, d) = (64usize, 8usize);
        let mut logits0 = vec![0.0f32; v];
        logits0[7] = 10.0; // argmax = 7, top-1 well above 0.5
        let logits1 = vec![0.0f32; v]; // flat: top-1 = 1/64 < 0.5
        let logits0 = Array::from_slice(&logits0, &[1, v], Device::Cpu)?;
        let logits1 = Array::from_slice(&logits1, &[1, v], Device::Cpu)?;

        let calls = std::cell::Cell::new(0usize);
        let mut state = MockState::new(1);
        let mut run = |st: &mut MockState, m: usize, _h_in: &Array, toks: &[u32], mode: DraftLogitsMode<'_>| -> Result<(Array, Option<Array>)> {
            assert_eq!(m, 0, "single-block cascade only runs block 0");
            calls.set(calls.get() + 1);
            st.meta_mut().lens[0] += toks.len();
            let out = Array::from_slice(&vec![0.0f32; toks.len() * d], &[1, toks.len(), d], Device::Cpu)?;
            let logits = (!matches!(mode, DraftLogitsMode::Skip)).then(|| if calls.get() == 1 { logits0.clone() } else { logits1.clone() });
            Ok((out, logits))
        };

        let h_last = Array::from_slice(&vec![0.0f32; d], &[1, 1, d], Device::Cpu)?;
        let draft = propose(
            &mut run,
            &mut state,
            ProposeArgs {
                vocab_size: v,
                h_last: &h_last,
                verified_tok: 5,
                stop_ids: &[],
                max_draft: 2,
                grammar: None,
                sampling: None,
                p_min: 0.5,
                pruned_head: None,
            },
        )?;
        assert_eq!(draft, vec![7], "d1 kept, flat d2 stopped by p_min");
        assert_eq!(state.meta().lens, vec![1], "state rewound to the committed verified token");
        assert_eq!(state.rewinds, vec![vec![1]], "one rewind back to the verified lens");
        assert_eq!(calls.get(), 2, "populate + one chained step");
        Ok(())
    }
}
