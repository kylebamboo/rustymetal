//! Batched greedy / grammar-constrained draft proposal for `blk.N` (split from `mtp_batch.rs`).

use super::{Qwen4MtpHead, Qwen4MtpState};
use crate::grammar::{DraftMaskPlan, GrammarDraftProbe, VocabByteTrie};
use crate::mtp::PrunedDraftHead;
use crate::nn::LlamaModel;
use crate::{Array, Error, Result};

impl Qwen4MtpHead {
    /// Propose up to `k_per_slot[s]` greedy (optionally grammar-constrained) draft tokens across `B`
    /// slots, sharing a single `blk.N` weight read per draft step, and rewinding every `states[s]`
    /// back to its pre-draft length before returning.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_batch(
        &self,
        model: &LlamaModel,
        prev_hcs: &[&Array],
        anchor_tokens: &[u32],
        states: &mut [&mut Qwen4MtpState],
        stop_ids: &[u32],
        k_per_slot: &[usize],
        probes: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>>,
    ) -> Result<Vec<Vec<u32>>> {
        let allow_none = vec![false; prev_hcs.len()];
        self.propose_draft_batch_with_head(
            model,
            prev_hcs,
            anchor_tokens,
            states,
            stop_ids,
            k_per_slot,
            probes,
            None,
            &allow_none,
        )
    }

    /// As [`Self::propose_draft_batch`], routing eligible greedy non-`Multiple` slots
    /// (`allow_pruned_per_slot[s] && matches!(plan, DraftMaskPlan::Dormant)`) through
    /// `pruned_head` while keeping sampled (`!allow_pruned_per_slot[s]`) and active
    /// `DraftMaskPlan::Multiple` grammar siblings on the full `head_linear()`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_batch_with_head(
        &self,
        model: &LlamaModel,
        prev_hcs: &[&Array],
        anchor_tokens: &[u32],
        states: &mut [&mut Qwen4MtpState],
        stop_ids: &[u32],
        k_per_slot: &[usize],
        mut probes: Vec<Option<(&mut GrammarDraftProbe, &VocabByteTrie)>>,
        pruned_head: Option<&PrunedDraftHead>,
        allow_pruned_per_slot: &[bool],
    ) -> Result<Vec<Vec<u32>>> {
        let b = prev_hcs.len();
        if b != anchor_tokens.len()
            || b != states.len()
            || b != k_per_slot.len()
            || b != probes.len()
            || b != allow_pruned_per_slot.len()
        {
            return Err(Error::InvalidArgument(format!(
                "propose_draft_batch_with_head: mismatched lengths ({b}, {}, {}, {}, {}, {})",
                anchor_tokens.len(),
                states.len(),
                k_per_slot.len(),
                probes.len(),
                allow_pruned_per_slot.len(),
            )));
        }
        if b == 0 {
            return Ok(Vec::new());
        }
        if b == 1 {
            if k_per_slot[0] == 0 {
                return Ok(vec![Vec::new()]);
            }
            let step_pruned = pruned_head.filter(|_| allow_pruned_per_slot[0]);
            let d = self.propose_draft_with_sampling_and_head(
                model,
                prev_hcs[0],
                anchor_tokens[0],
                states[0],
                stop_ids,
                k_per_slot[0],
                probes.pop().flatten(),
                None,
                0.0,
                step_pruned,
            )?;
            return Ok(vec![d]);
        }
        let k_max = k_per_slot.iter().copied().max().unwrap_or(0);
        let mut drafts: Vec<Vec<u32>> = k_per_slot.iter().map(|&k| Vec::with_capacity(k)).collect();
        if k_max == 0 {
            return Ok(drafts);
        }
        let saved_lens: Vec<usize> = states.iter().map(|s| s.len()).collect();
        let mut cur_hcs: Vec<Array> = prev_hcs.iter().map(|a| (*a).clone()).collect();
        let mut cur_toks: Vec<u32> = anchor_tokens.to_vec();
        let mut active: Vec<bool> = k_per_slot.iter().map(|&k| k > 0).collect();

        let res: Result<()> = (|| {
            for step in 0..k_max {
                let mut step_slots = Vec::new();
                let mut plans = Vec::new();
                let mut dead_end_flags = Vec::new();
                let mut full_logit_rows = Vec::new();
                let mut pruned_logit_rows = Vec::new();
                let mut commit_state = Vec::new();
                // Prepare per-slot draft masks in parallel when >= 2 active slots hold grammar probes.
                let mut prep_plans: Vec<Option<(DraftMaskPlan, bool)>> = (0..b).map(|_| None).collect();
                let vocab_size = model.config.vocab_size;
                let probe_count = (0..b)
                    .filter(|&s| active[s] && step < k_per_slot[s] && probes[s].is_some())
                    .count();
                if probe_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((s, pr), out) in probes.iter_mut().enumerate().zip(prep_plans.iter_mut()) {
                            if !active[s] || step >= k_per_slot[s] {
                                continue;
                            }
                            if let Some((probe, trie)) = pr.as_mut() {
                                sc.spawn(move || {
                                    *out = Some(match probe.prepare_draft_mask(vocab_size, trie) {
                                        Ok(p) => (p, false),
                                        Err(_) => (DraftMaskPlan::Forced(0), true),
                                    });
                                });
                            }
                        }
                    });
                }

                for s in 0..b {
                    if !active[s] || step >= k_per_slot[s] {
                        continue;
                    }
                    let (plan, dead_end) = if let Some((p, de)) = prep_plans[s].take() {
                        if de && step > 0 {
                            active[s] = false;
                            continue;
                        }
                        (p, de)
                    } else {
                        match &mut probes[s] {
                            Some((probe, trie)) => match probe.prepare_draft_mask(vocab_size, trie) {
                                Ok(p) => (p, false),
                                Err(_) => {
                                    // Grammar dead-end: deactivate this slot without failing sibling slots.
                                    // On `step == 0`, still advance `state` by the verified anchor token (`saved + 1`).
                                    if step > 0 {
                                        active[s] = false;
                                        continue;
                                    }
                                    (DraftMaskPlan::Forced(0), true)
                                }
                            },
                            None => (DraftMaskPlan::Dormant, false),
                        }
                    };
                    let will_continue = !dead_end && step + 1 < k_per_slot[s];
                    // On the final draft step (`step > 0 && !will_continue`), a grammar-`Forced(t)`
                    // slot needs no logits, no `next_hc`, and no state update — emit `t` directly
                    // without running `blk.N` for it at all!
                    if step > 0 && !will_continue && let DraftMaskPlan::Forced(t) = plan {
                        if stop_ids.contains(&t) {
                            active[s] = false;
                        } else if let Some((probe, trie)) = probes[s].as_mut()
                            && probe.accept_token(trie, t).is_err()
                        {
                            active[s] = false;
                        } else {
                            drafts[s].push(t);
                        }
                        continue;
                    }
                    match plan {
                        DraftMaskPlan::Dormant if pruned_head.is_some() && allow_pruned_per_slot[s] => {
                            pruned_logit_rows.push(step_slots.len());
                        }
                        DraftMaskPlan::Dormant | DraftMaskPlan::Multiple => {
                            full_logit_rows.push(step_slots.len());
                        }
                        DraftMaskPlan::Forced(_) => {}
                    }
                    commit_state.push(step == 0 || will_continue);
                    step_slots.push(s);
                    plans.push(plan);
                    dead_end_flags.push(dead_end);
                }
                if step_slots.is_empty() {
                    break;
                }
                let hc_refs: Vec<&Array> = step_slots.iter().map(|&s| &cur_hcs[s]).collect();
                let step_toks: Vec<u32> = step_slots.iter().map(|&s| cur_toks[s]).collect();
                let mut step_states = collect_mut_mtp_states(states, &step_slots)?;
                let (next_hcs, full_logits_opt, pruned_logits_opt) = {
                    let _step_readout = LlamaModel::gather_draft_readout_rows(&step_slots)?;
                    self.forward_step_batch_1tok(
                        model,
                        &hc_refs,
                        &step_toks,
                        &mut step_states,
                        &full_logit_rows,
                        &pruned_logit_rows,
                        pruned_head,
                        &commit_state,
                    )?
                };

                // Evaluate full and pruned multi-row argmax + committed state arrays in ONE `eval_single_cb`.
                let full_argmax_all = match full_logits_opt.as_ref() {
                    Some(lg) => Some(lg.try_argmax(-1)?),
                    None => None,
                };
                let pruned_argmax_all = match pruned_logits_opt.as_ref() {
                    Some(lg) => Some(lg.try_argmax(-1)?),
                    None => None,
                };
                let mut slot_full_lg_idx: Vec<Option<usize>> = vec![None; step_slots.len()];
                let mut slot_pruned_lg_idx: Vec<Option<usize>> = vec![None; step_slots.len()];
                let mut full_logit_rows_arr: Vec<Option<Array>> = vec![None; step_slots.len()];
                if let Some(ref lg) = full_logits_opt {
                    for (lg_i, &j) in full_logit_rows.iter().enumerate() {
                        slot_full_lg_idx[j] = Some(lg_i);
                        if matches!(plans[j], DraftMaskPlan::Multiple) {
                            full_logit_rows_arr[j] = Some(lg.try_slice(0, lg_i, lg_i + 1)?);
                        }
                    }
                }
                if pruned_logits_opt.is_some() {
                    for (lg_i, &j) in pruned_logit_rows.iter().enumerate() {
                        slot_pruned_lg_idx[j] = Some(lg_i);
                    }
                }
                {
                    let mut roots: Vec<&Array> = Vec::new();
                    for (j, &s) in step_slots.iter().enumerate() {
                        if commit_state[j] {
                            roots.extend(states[s].arrays());
                        }
                        if !dead_end_flags[j] && step + 1 < k_per_slot[s] {
                            roots.push(&next_hcs[j]);
                        }
                        if let Some(ref r) = full_logit_rows_arr[j] {
                            roots.push(r);
                        }
                    }
                    if let Some(ref am) = full_argmax_all {
                        roots.push(am);
                    }
                    if let Some(ref am) = pruned_argmax_all {
                        roots.push(am);
                    }
                    if !roots.is_empty() {
                        crate::eval::eval_single_cb(&roots)?;
                    }
                }
                #[cfg(test)]
                tests::observe_full_logits(step, &step_slots, &full_logit_rows, full_logits_opt.as_ref())?;
                let full_argmax_bits = read_batched_argmax(full_argmax_all.as_ref(), full_logit_rows.len())?;
                let pruned_argmax_bits =
                    read_batched_argmax(pruned_argmax_all.as_ref(), pruned_logit_rows.len())?;

                // Fast-path: accept GPU top-1 directly when grammar-legal (0 CPU logit scan);
                // only scan CPU logits (in parallel when >= 2 slots miss) if top-1 is illegal.
                let mut masked_toks: Vec<Option<Result<u32>>> = (0..b).map(|_| None).collect();
                let mut slot_row_map: Vec<Option<&Array>> = vec![None; b];
                let mut multi_count = 0usize;
                for (j, &s) in step_slots.iter().enumerate() {
                    if !dead_end_flags[j]
                        && matches!(plans[j], DraftMaskPlan::Multiple)
                        && let Some(ref row) = full_logit_rows_arr[j]
                    {
                        if let Some(lg_i) = slot_full_lg_idx[j]
                            && let Some(&top1) = full_argmax_bits.get(lg_i)
                            && let Some((probe, _)) = probes[s].as_ref()
                            && probe.is_token_allowed(top1)
                        {
                            masked_toks[s] = Some(Ok(top1));
                            continue;
                        }
                        slot_row_map[s] = Some(row);
                        multi_count += 1;
                    }
                }
                if multi_count >= 2 {
                    std::thread::scope(|sc| {
                        for ((pr, row_opt), out) in
                            probes.iter_mut().zip(slot_row_map.iter()).zip(masked_toks.iter_mut())
                        {
                            if let (Some((probe, _)), Some(row)) = (pr.as_mut(), *row_opt) {
                                sc.spawn(move || {
                                    *out = Some(probe.masked_argmax_evaluated(row));
                                });
                            }
                        }
                    });
                }

                for ((j, &s), (plan, next_hc)) in step_slots.iter().enumerate().zip(plans.into_iter().zip(next_hcs)) {
                    if dead_end_flags[j] {
                        active[s] = false;
                        continue;
                    }
                    let next_tok = match plan {
                        DraftMaskPlan::Forced(t) => t,
                        DraftMaskPlan::Dormant => {
                            if let Some(pg_i) = slot_pruned_lg_idx[j] {
                                let ph = pruned_head
                                    .ok_or_else(|| Error::Internal("missing PrunedDraftHead".into()))?;
                                let sub_idx = pruned_argmax_bits
                                    .get(pg_i)
                                    .copied()
                                    .ok_or_else(|| Error::Internal("empty draft argmax".into()))?;
                                ph.remap_token(sub_idx)?
                            } else {
                                let lg_i = slot_full_lg_idx[j]
                                    .ok_or_else(|| Error::Internal("missing draft argmax".into()))?;
                                full_argmax_bits
                                    .get(lg_i)
                                    .copied()
                                    .ok_or_else(|| Error::Internal("empty draft argmax".into()))?
                            }
                        }
                        DraftMaskPlan::Multiple => {
                            if let Some(res_tok) = masked_toks[s].take() {
                                res_tok?
                            } else {
                                let row = full_logit_rows_arr[j]
                                    .as_ref()
                                    .ok_or_else(|| Error::Internal("missing draft logits".into()))?;
                                let (probe, _) = probes[s]
                                    .as_mut()
                                    .ok_or_else(|| Error::Internal("missing grammar probe".into()))?;
                                probe.masked_argmax_evaluated(row)?
                            }
                        }
                    };
                    if stop_ids.contains(&next_tok) {
                        active[s] = false;
                        continue;
                    }
                    if let Some((probe, trie)) = probes[s].as_mut()
                        && probe.accept_token(trie, next_tok).is_err()
                    {
                        active[s] = false;
                        continue;
                    }
                    drafts[s].push(next_tok);
                    cur_hcs[s] = next_hc;
                    cur_toks[s] = next_tok;
                }
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                // Keep `state.len` strictly at `saved + 1` (anchor token committed), matching
                // `propose_draft_with_grammar`: any chained `d_1..` cells will be overwritten with
                // true main-decoder `res_hc` once verified.
                for ((st, saved), &k) in states.iter_mut().zip(saved_lens).zip(k_per_slot) {
                    if k > 0 {
                        st.truncate(saved + 1);
                    }
                }
                Ok(drafts)
            }
            Err(e) => {
                for (st, saved) in states.iter_mut().zip(saved_lens) {
                    st.truncate(saved);
                }
                Err(e)
            }
        }
    }
}

fn collect_mut_mtp_states<'a>(
    states: &'a mut [&mut Qwen4MtpState],
    indices: &[usize],
) -> Result<Vec<&'a mut Qwen4MtpState>> {
    let mut out = Vec::with_capacity(indices.len());
    let (mut rest, mut offset) = (states, 0usize);
    for &idx in indices {
        if idx < offset || idx - offset >= rest.len() {
            return Err(Error::Internal("mtp batch indices not strictly sorted".into()));
        }
        let (_, tail) = rest.split_at_mut(idx - offset);
        let (head, next_rest) = tail
            .split_first_mut()
            .ok_or_else(|| Error::Internal("mtp batch empty tail".into()))?;
        out.push(&mut **head);
        rest = next_rest;
        offset = idx + 1;
    }
    Ok(out)
}

fn read_batched_argmax(gpu_argmax_all: Option<&Array>, expected_rows: usize) -> Result<Vec<u32>> {
    match gpu_argmax_all {
        Some(am) => {
            let bits = am.to_bits()?;
            if bits.len() != expected_rows {
                return Err(Error::Internal(format!(
                    "draft argmax len {} != logit rows {expected_rows}",
                    bits.len()
                )));
            }
            Ok(bits)
        }
        None if expected_rows == 0 => Ok(Vec::new()),
        None => Err(Error::Internal("missing draft argmax".into())),
    }
}

#[cfg(test)]
#[path = "../../../tests/support/tiny_qwen4.rs"]
mod tiny_qwen4;

#[cfg(test)]
mod tests {
    use super::{Qwen4MtpHead, Qwen4MtpState, read_batched_argmax, tiny_qwen4};
    use crate::eval::{LOCAL_COMMAND_BUFFERS, LOCAL_COUNTS, eval_single_cb};
    use crate::{Array, Device, Dtype, Result};

    type DraftRow = (usize, usize, Vec<u32>);

    thread_local! {
        static FULL_LOGITS: std::cell::RefCell<Option<std::sync::mpsc::Sender<DraftRow>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn observe_full_logits(
        step: usize, slots: &[usize], rows: &[usize], logits: Option<&Array>,
    ) -> Result<()> {
        FULL_LOGITS.with_borrow(|sink| {
            if let (Some(sink), Some(logits)) = (sink, logits) {
                for (row, &local_slot) in rows.iter().enumerate() {
                    let bits = logits.try_slice(0, row, row + 1)?.to_bits()?;
                    let _ = sink.send((step, slots[local_slot], bits));
                }
            }
            Ok(())
        })
    }

    #[test]
    fn subspace_qwen4_mixed_draft_depth_keeps_surviving_off_row_at_zero_ulp() -> Result<()> {
        use crate::nn::{Linear, Mixer};
        use crate::steer::bank::{HookPoint, SubspaceOverlay, override_readout_rows, test_bank};

        let path = crate::tmp_path::TmpPath::new("subspace_qwen4", "mixed-draft-depth.gguf");
        tiny_qwen4::write_dense_f32(&path)?;
        let mut model = crate::gguf::Gguf::open(&path, Device::Cpu)?.load_model()?;
        model.exec_mode = crate::ExecMode::Exact;
        let q4 = model.qwen4.as_ref().unwrap();
        let layer = &model.layers[3];
        let Mixer::Attention(attn) = &layer.mixer else { panic!("expected QSA") };
        let d = model.config.hidden_size;
        let hc = q4.config.hc_count;
        let head = Qwen4MtpHead {
            enorm: layer.input_norm.clone(),
            hnorm_w: layer.input_norm.weight.try_broadcast_to(&[hc, d])?,
            eh_proj: Linear::Dense {
                w: Array::from_slice(&tiny_qwen4::det_vec(37, d * 2 * d, 0.125), &[d, 2 * d], model.device)?,
                bias: None,
            },
            hc_attn: q4.layers[3].hc_attn.clone(),
            attn: attn.clone(),
            indexer: q4.layers[3].indexer.clone(),
            hc_ffn: q4.layers[3].hc_ffn.clone(),
            ffn: layer.mlp.clone(),
            hc_head: q4.head_hc.clone(),
            eps: model.config.rms_norm_eps,
        };
        let hidden = Array::from_slice(&tiny_qwen4::det_vec(51, hc * d, 0.25), &[1, 1, hc, d], model.device)?;
        let bank = test_bank(d, model.device, HookPoint::ReadoutPostNorm);
        let on = bank.select(&[(1, 1.0)])?;
        let cfg = crate::kvcache::KvCacheConfig::default();
        let mut solo_state = Qwen4MtpState::new(cfg);
        let (carry, first) = head.forward_step(&model, &hidden, &[5], Some(&mut solo_state), true)?;
        let first = first.unwrap();
        let first_token = first.try_argmax(-1)?.to_bits()?[0];
        let (_, second) = head.forward_step(
            &model, &carry, &[first_token], Some(&mut solo_state.clone()), true,
        )?;
        let second = second.unwrap().to_bits()?;
        {
            let _readout = on.override_readout()?;
            let (_, steered) = head.forward_step(&model, &carry, &[first_token], Some(&mut solo_state), true)?;
            assert_ne!(steered.unwrap().to_bits()?, second);
        }

        let _readout = override_readout_rows(&[(1, on), (1, SubspaceOverlay::default())])?;
        let mut on_state = Qwen4MtpState::new(cfg);
        let mut off_state = Qwen4MtpState::new(cfg);
        let (tx, rx) = std::sync::mpsc::channel();
        FULL_LOGITS.set(Some(tx));
        let drafts = head.propose_draft_batch(
            &model, &[&hidden, &hidden], &[5, 5], &mut [&mut on_state, &mut off_state],
            &[], &[1, 2], vec![None, None],
        );
        FULL_LOGITS.set(None);
        let drafts = drafts?;
        assert_eq!((drafts[0].len(), drafts[1].len()), (1, 2));
        let rows: Vec<_> = rx.try_iter().collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1], (0, 1, first.to_bits()?));
        assert_eq!(rows[2], (1, 1, second));
        Ok(())
    }

    #[test]
    fn multi_row_argmax_single_cb_matches_per_row_bit_exact() -> Result<()> {
        for (rows, vocab, want_dispatches) in [(4usize, 64usize, 1usize), (4, 2048 + 37, 2)] {
            let mut vals = vec![-5.0f32; rows * vocab];
            // Row 0: tie broken by smallest index; Row 1: +0.0 beats -0.0; Row 2: NaN wins first; Row 3: all -inf -> 0.
            vals[7] = 3.25;
            vals[vocab - 1] = 3.25;
            for v in &mut vals[vocab..2 * vocab] {
                *v = f32::NEG_INFINITY;
            }
            vals[vocab + 2] = -0.0;
            vals[vocab + 9] = 0.0;
            vals[2 * vocab + 5] = 10.0;
            vals[2 * vocab + 11] = f32::NAN;
            vals[2 * vocab + 19] = f32::NAN;
            for v in &mut vals[3 * vocab..4 * vocab] {
                *v = f32::NEG_INFINITY;
            }
            for dt in [Dtype::F32, Dtype::BF16] {
                let lg = Array::from_slice(&vals, &[rows, vocab], Device::Gpu)?.try_astype(dt)?;
                lg.eval()?;
                // Per-row baseline
                let per_row: Vec<Array> = (0..rows)
                    .map(|r| lg.try_slice(0, r, r + 1)?.try_argmax(-1))
                    .collect::<Result<_>>()?;
                let per_refs: Vec<&Array> = per_row.iter().collect();
                crate::eval(&per_refs)?;
                let want: Vec<u32> = per_row
                    .iter()
                    .map(|a| Ok(a.to_bits()?[0]))
                    .collect::<Result<_>>()?;

                // Multi-row single-CB fast path
                let am = lg.try_argmax(-1)?;
                let (d0, cb0) = (LOCAL_COUNTS.with(|c| c.get()).0, LOCAL_COMMAND_BUFFERS.with(|c| c.get()));
                eval_single_cb(&[&am])?;
                let (d1, cb1) = (LOCAL_COUNTS.with(|c| c.get()).0, LOCAL_COMMAND_BUFFERS.with(|c| c.get()));
                assert_eq!(cb1 - cb0, 1, "expected 1 CB for multi-row argmax");
                assert_eq!(d1 - d0, want_dispatches, "multi-row argmax dispatches for ({rows}, {vocab}, {dt:?})");
                let got = read_batched_argmax(Some(&am), rows)?;
                assert_eq!(got, want, "0-ULP mismatch for ({rows}, {vocab}, {dt:?})");
            }
        }
        Ok(())
    }

    #[test]
    fn read_batched_argmax_checks_row_count() -> Result<()> {
        assert!(read_batched_argmax(None, 0)?.is_empty());
        assert!(read_batched_argmax(None, 1).is_err());
        let lg = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], Device::Gpu)?;
        let am = lg.try_argmax(-1)?;
        eval_single_cb(&[&am])?;
        assert_eq!(read_batched_argmax(Some(&am), 2)?, vec![1, 1]);
        assert!(read_batched_argmax(Some(&am), 3).is_err());
        Ok(())
    }
}
