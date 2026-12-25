//! MTP draft and KV-sync for a decode chunk.
//!
//! Qwen4 keeps one batched `propose_draft_batch` / `populate_state_only_batch` over the chunk.
//! DeepSeek2 and Glm5Next call the per-slot `MtpHeadRef` methods. CascadeMeta stays inside
//! those per-slot proposes.

use super::super::radix::EngineSlot;
use crate::grammar::{GrammarDraftProbe, GrammarSession, VocabByteTrie};
use crate::mtp::{MtpHeadRef, PrunedDraftHead};
use crate::nn::LlamaModel;
use crate::qwen4::{Qwen4MtpHead, Qwen4MtpState};
use crate::{Array, Error, Result};

#[allow(clippy::type_complexity)]
fn collect_mut_qwen4<'a>(
    slots: &'a mut [EngineSlot],
    indices: &[usize],
) -> Result<(Vec<&'a mut Qwen4MtpState>, Vec<Option<GrammarDraftProbe<'a>>>)> {
    let mut mtp_out = Vec::with_capacity(indices.len());
    let mut probe_out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (slots, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("batch mtp slot indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("batch mtp empty tail".into()))?;
        let ms = head
            .mtp_state
            .as_mut()
            .and_then(crate::mtp::MtpState::as_qwen4_mut)
            .ok_or_else(|| Error::Internal("batch mtp slot missing Qwen4 mtp_state".into()))?;
        let probe = head
            .active
            .as_mut()
            .and_then(|a| a.grammar_session.as_mut())
            .map(GrammarSession::draft_probe);
        mtp_out.push(ms);
        probe_out.push(probe);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok((mtp_out, probe_out))
}

#[allow(clippy::too_many_arguments)]
fn qwen4_propose(
    mtp: &Qwen4MtpHead,
    model: &LlamaModel,
    slots: &mut [EngineSlot],
    indices: &[usize],
    prev_hcs: &[Array],
    anchors: &[u32],
    ks: &[usize],
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    pruned_head: Option<&PrunedDraftHead>,
) -> Result<Vec<Vec<u32>>> {
    let allow_pruned: Vec<bool> = indices
        .iter()
        .map(|&idx| {
            slots[idx]
                .active
                .as_ref()
                .is_some_and(|a| !PrunedDraftHead::should_bypass_temperature(a.job.params.temperature))
        })
        .collect();
    let prev_refs: Vec<&Array> = prev_hcs.iter().collect();
    let (mut mtp_states, mut mtp_probes) = collect_mut_qwen4(slots, indices)?;
    let probe_args: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>> =
        mtp_probes.iter_mut().map(|p| p.as_mut().zip(vocab_trie)).collect();
    mtp.propose_draft_batch_with_head(
        model,
        &prev_refs,
        anchors,
        &mut mtp_states,
        stop_ids,
        ks,
        probe_args,
        pruned_head,
        &allow_pruned,
    )
}

/// Greedy (optionally grammar-constrained) drafts for `indices`, in that order. The per-slot
/// DeepSeek2 / Glm5Next heads stop a draft token whose top-1 probability is below `p_min`.
#[allow(clippy::too_many_arguments)]
pub(super) fn propose_drafts(
    model: &LlamaModel,
    head: MtpHeadRef<'_>,
    slots: &mut [EngineSlot],
    indices: &[usize],
    prev_hcs: &[Array],
    anchors: &[u32],
    ks: &[usize],
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    p_min: f32,
    pruned_head: Option<&PrunedDraftHead>,
) -> Result<Vec<Vec<u32>>> {
    let n = indices.len();
    if n != prev_hcs.len() || n != anchors.len() || n != ks.len() {
        return Err(Error::Internal(format!(
            "batch mtp propose: mismatched lengths ({n}, {}, {}, {})",
            prev_hcs.len(),
            anchors.len(),
            ks.len()
        )));
    }
    if let MtpHeadRef::Qwen4(mtp) = head
        && indices.iter().all(|&idx| slots[idx].lora.adapter.is_none())
    {
        return qwen4_propose(
            mtp,
            model,
            slots,
            indices,
            prev_hcs,
            anchors,
            ks,
            stop_ids,
            vocab_trie,
            pruned_head,
        );
    }
    let mut drafts = Vec::with_capacity(n);
    for (i, &idx) in indices.iter().enumerate() {
        let slot = &mut slots[idx];
        let _lora = slot.lora.override_guard();
        let ms = slot
            .mtp_state
            .as_mut()
            .ok_or_else(|| Error::Internal("batch mtp slot missing mtp_state".into()))?;
        let allow_pruned = slot
            .active
            .as_ref()
            .is_some_and(|a| !PrunedDraftHead::should_bypass_temperature(a.job.params.temperature));
        let step_pruned = pruned_head.filter(|_| allow_pruned);
        let mut g_probe = slot.active.as_mut().and_then(|a| a.grammar_session.as_mut()).map(GrammarSession::draft_probe);
        let g_draft = g_probe.as_mut().zip(vocab_trie);
        drafts.push(head.propose_draft_with_sampling_and_head(
            model, &prev_hcs[i], anchors[i], ms, stop_ids, ks[i], g_draft, None, p_min, step_pruned,
        )?);
    }
    Ok(drafts)
}

/// Sync each slot's MTP cache over the tokens this verify step committed.
pub(super) fn populate_states(
    model: &LlamaModel,
    head: MtpHeadRef<'_>,
    slots: &mut [EngineSlot],
    indices: &[usize],
    hcs: &[Array],
    tokens: &[Vec<u32>],
) -> Result<()> {
    let n = indices.len();
    if n != hcs.len() || n != tokens.len() {
        return Err(Error::Internal(format!(
            "batch mtp populate: mismatched lengths ({n}, {}, {})",
            hcs.len(),
            tokens.len()
        )));
    }
    if let MtpHeadRef::Qwen4(mtp) = head
        && indices.iter().all(|&idx| slots[idx].lora.adapter.is_none())
    {
        let hc_refs: Vec<&Array> = hcs.iter().collect();
        let tok_refs: Vec<&[u32]> = tokens.iter().map(Vec::as_slice).collect();
        let (mut mtp_states, _) = collect_mut_qwen4(slots, indices)?;
        return mtp.populate_state_only_batch(model, &hc_refs, &tok_refs, &mut mtp_states);
    }
    for (i, &idx) in indices.iter().enumerate() {
        let _lora = slots[idx].lora.override_guard();
        let ms = slots[idx]
            .mtp_state
            .as_mut()
            .ok_or_else(|| Error::Internal("batch mtp slot missing mtp_state".into()))?;
        head.populate_state_only(model, &hcs[i], &tokens[i], ms)?;
    }
    Ok(())
}
