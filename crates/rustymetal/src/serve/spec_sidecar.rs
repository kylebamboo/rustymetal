//! Target-conditioned proposals and shared single-slot verification.

use super::radix::{ActiveJob, EngineSlot, emit_verified_token, sample_one};
use super::spec::{SpecCtx, SpecSource};
use crate::grammar::{GrammarSession, VocabByteTrie};
use crate::mtp::DraftSampling;
use crate::mtp::sidecar::SidecarDraftHead;
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};

pub(super) fn load(
    path: &std::path::Path,
    model: &LlamaModel,
    tok: &Tokenizer,
    cfg: &super::ServeConfig,
    mounted_digest: Option<[u8; 32]>,
) -> Result<SidecarDraftHead> {
    SidecarDraftHead::validate_target(model, &cfg.kv_config)?;
    let mode = (cfg.pruned_draft_head.is_enabled()
        || cfg
            .explicit_tune_overrides
            .contains(super::config::ExplicitServeOverrides::PRUNED_DRAFT_HEAD))
    .then_some(cfg.pruned_draft_head);
    SidecarDraftHead::load_with_wsp_digest(
        path,
        model,
        tok,
        mode,
        cfg.pruned_draft_head_table.as_deref(),
        mounted_digest.or(model.wsp_patch_digest()),
    )
}

/// Continue ordinary batched decoding when live headroom rules out every sidecar.
pub(super) fn needs_slot_steps(spec: &SpecCtx<'_>, slots: &[EngineSlot]) -> bool {
    if spec.sidecar.is_none() {
        return false;
    }
    let active = slots.iter().filter(|slot| slot.active.is_some()).count();
    slots.iter().any(|slot| {
        slot.active.as_ref().is_some_and(|act| {
            act.job.allow_spec() && (!act.spec_stats.sidecar_checked
                || (act.spec_stats.sidecar.is_some()
                    && spec.depth_cap(spec.cfg.draft_max, slot.cache.len(), active) != 0))
        })
    })
}

pub(super) fn last_hidden(
    h: Option<Array>, target_width: usize, keep: Option<usize>,
) -> Result<Option<Array>> {
    h.map(|h| {
        let h = crate::mtp::sidecar::hidden_rows(&h, target_width)?;
        let rows = h.shape()[0];
        let i = keep.unwrap_or(rows).saturating_sub(1);
        h.try_slice(0, i, i + 1)?.try_copy()
    })
    .transpose()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose(
    spec: &SpecCtx<'_>,
    model: &LlamaModel,
    stop: &[u32],
    trie: Option<&VocabByteTrie>,
    slot: &EngineSlot,
    act: &mut ActiveJob,
    sampled: u32,
    k: usize,
) -> Result<Vec<u32>> {
    let (Some(head), Some(state), Some(previous)) = (
        spec.sidecar,
        act.spec_stats.sidecar.as_mut(),
        &slot.mtp_last_hc,
    ) else {
        return Ok(Vec::new());
    };
    let mut probe = act
        .grammar_session
        .as_mut()
        .map(GrammarSession::draft_probe);
    let sampling = DraftSampling {
        params: &act.job.params,
        state: &act.sampler,
        seed: act.job.seed,
        base_step: act.completion_tokens,
    };
    match head.propose_k(
        model,
        state,
        slot.cache.len(),
        previous,
        sampled,
        k,
        spec.cfg.draft_p_min,
        stop,
        probe.as_mut().zip(trie),
        Some(&sampling),
    ) {
        Ok(tokens) => Ok(tokens),
        Err(err) => {
            eprintln!("draft head: proposal failed; continuing with target decoding: {err}");
            act.spec_stats.sidecar = None;
            Ok(Vec::new())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify(
    spec: &SpecCtx<'_>,
    model: &LlamaModel,
    tok: &Tokenizer,
    stop_ids: &[u32],
    vocab_trie: Option<&VocabByteTrie>,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    sampled: u32,
    src: SpecSource,
    draft: &[u32],
    metrics: Option<&super::metrics::ServeMetrics>,
) -> Result<Option<bool>> {
    let prompt_len = act.job.prompt_tokens.len();
    let base_len = slot.cache.len();
    let mut verify_in = Vec::with_capacity(1 + draft.len());
    verify_in.push(sampled);
    verify_in.extend_from_slice(draft);
    let sidecar = spec.sidecar.filter(|_| src == SpecSource::Sidecar);
    let (all_logits, hidden) = {
        let cache = slot.cache.require_contiguous_mut()?;
        let all_logits = if sidecar.is_some() {
            cache.forward_speculative(model, &verify_in)?
        } else {
            cache.with_sealed_verify(verify_in.len(), |cache| model.forward(&verify_in, cache, false))?
        };
        let hidden = if sidecar.is_some() {
            cache.take_mtp_hidden()
        } else {
            None
        };
        let mut roots = cache.arrays();
        roots.push(&all_logits);
        roots.extend(hidden.iter());
        crate::eval(&roots)?;
        (all_logits, hidden)
    };
    slot.cached_tokens.push(sampled);
    for (i, &d_tok) in draft.iter().enumerate() {
        let row = all_logits.try_slice(0, i, i + 1)?;
        let g_step = act.grammar_session.as_mut().zip(vocab_trie);
        let v_tok = sample_one(
            &row,
            &act.job.params,
            &mut act.sampler,
            g_step,
            act.job.seed,
            act.completion_tokens,
            &mut act.job.ext,
        )?;
        let done = emit_verified_token(tok, stop_ids, vocab_trie, prompt_len, act, v_tok, metrics)?;
        if done || v_tok != d_tok {
            spec.record(act, src, draft.len(), i + usize::from(v_tok == d_tok));
            let keep = base_len + 1 + i;
            if sidecar.is_some() {
                slot.cache.require_contiguous_mut()?.truncate_speculative(keep)?;
                finish_sidecar(sidecar, model, slot, act, hidden, base_len, &draft[..i])?;
            } else {
                slot.cache.require_contiguous_mut()?.truncate_stateless(keep)?;
            }
            slot.cached_tokens.truncate(keep);
            if !done {
                act.pld_miss = i == 0;
                act.pending_token = Some(v_tok);
            }
            return Ok(Some(done));
        }
        slot.cached_tokens.push(v_tok);
    }
    spec.record(act, src, draft.len(), draft.len());
    if sidecar.is_some() {
        slot.cache.require_contiguous_mut()?.clear_speculative();
        finish_sidecar(sidecar, model, slot, act, hidden, base_len, draft)?;
    }
    act.pld_miss = false;
    act.next_logits = Some(all_logits.try_slice(0, draft.len(), draft.len() + 1)?);
    Ok(Some(false))
}

fn finish_sidecar(
    sidecar: Option<&SidecarDraftHead>,
    model: &LlamaModel,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    hidden: Option<Array>,
    base: usize,
    accepted: &[u32],
) -> Result<()> {
    let (Some(head), Some(state), Some(hidden)) =
        (sidecar, act.spec_stats.sidecar.as_mut(), hidden)
    else {
        return Err(Error::Internal(
            "draft head: verify missing target hidden rows".into(),
        ));
    };
    let width = model.config.hidden_size;
    let hidden = crate::mtp::sidecar::hidden_rows(&hidden, width)?;
    slot.mtp_last_hc = last_hidden(Some(hidden.clone()), width, Some(1 + accepted.len()))?;
    if let Err(err) = head.advance_verified(model, state, base + 1, &hidden, accepted) {
        eprintln!("draft head: proposal failed; continuing with target decoding: {err}");
        act.spec_stats.sidecar = None;
    }
    Ok(())
}

impl super::ServeConfig {
    /// Bind speculative verification to measured host headroom without changing the
    /// configured context, slot count, KV format, or prefill policy.
    #[doc(hidden)]
    pub fn resolve_spec_headroom(
        &mut self,
        path: &std::path::Path,
        model: &LlamaModel,
        draft_bytes: u64,
    ) {
        use crate::preflight::autotune::{KnobSolveRequest, ModelByteInventory, solve_knobs};
        if self.embeddings_only || model.device == crate::Device::Cpu {
            return;
        }
        let Ok(mut inventory) = ModelByteInventory::from_path(path) else {
            return;
        };
        inventory.resident_weight_bytes = model.weight_bytes() as u64;
        let candidate = if draft_bytes != 0 || self.draft_head.is_some() {
            self.spec.draft_max
        } else {
            let mtp = model.effective_mtp_draft_k(self.mtp_draft_k);
            let ngram = if self.spec.ngram == Some(false) {
                0
            } else {
                self.spec.ngram_draft_max
            };
            mtp.max(ngram)
        };
        let request = KnobSolveRequest {
            target_slots: self.slots,
            target_ctx: self.ctx_size,
            spec_k: candidate,
            uses_mtp_or_draft: candidate > 0,
            tq4_supported: self.kv_config.quant.is_some_and(|q| q.is_tq4()),
            extra_resident_bytes: draft_bytes
                .saturating_add(crate::alloc::max_cached_bytes() as u64),
            ..Default::default()
        };
        if let Ok(solved) = solve_knobs(&inventory, &crate::preflight::probe(), &request) {
            self.spec.max_ctx = self.spec.max_ctx.min(solved.spec_max_ctx);
            self.spec.max_slots = self.spec.max_slots.min(solved.spec_max_slots);
        }
    }
}

pub(super) fn check_draft_embeddings(cfg: &super::router::ModelEntryConfig, has_draft: bool) -> Result<()> {
    if cfg.serve.embeddings_only {
        if cfg.serve.mtp_model.is_some() {
            return Err(Error::InvalidArgument(
                crate::mtp::nemochonk_sidecar::MTP_MODEL_EMBEDDINGS_ERR.into(),
            ));
        }
        if cfg.draft_path.is_some() || has_draft || cfg.serve.draft_head.is_some() {
            let flag = if cfg.serve.draft_head.is_some() { "--draft-head" } else { "--draft-model" };
            return Err(Error::InvalidArgument(format!("--embeddings cannot be combined with {flag}")));
        }
    }
    Ok(())
}

pub(super) fn validate_draft_startup(cfg: &super::router::ModelEntryConfig) -> Result<()> {
    check_draft_embeddings(cfg, false)?;
    if let Some(head) = cfg.serve.draft_head.as_deref()
        && !SidecarDraftHead::recognizes(head)?
    {
        return Err(Error::InvalidArgument(
            "--draft-head requires a rustymetal.draft_head sidecar".into(),
        ));
    }
    if let Some(mp) = cfg.serve.mtp_model.as_deref() {
        crate::mtp::nemochonk_sidecar::check_cli_conflicts(
            true,
            cfg.serve.mtp_draft_k,
            !cfg.serve.lora.is_empty() || cfg.serve.lora_init_without_apply,
            cfg.draft_path.is_some() || cfg.serve.draft_head.is_some(),
        )?;
        if let Some(trunk) = cfg.path.as_deref() {
            crate::mtp::nemochonk_sidecar::precheck_mtp_model(
                trunk,
                mp,
                crate::encoder::is_encoder_path(trunk),
            )?;
        } else if SidecarDraftHead::recognizes(mp).unwrap_or(false) {
            return Err(Error::InvalidArgument(
                crate::mtp::nemochonk_sidecar::MTP_MODEL_DRAFT_HEAD_ERR.into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn mtp_model_kv_bytes(cfg: &super::router::ModelEntryConfig, slots: usize) -> u64 {
    if cfg.serve.mtp_model.is_some() {
        crate::mtp::nemochonk_sidecar::NEMO_MTP_KV_BYTES_PER_TOKEN
            .saturating_mul(cfg.serve.ctx_size as u64)
            .saturating_mul(slots as u64)
    } else {
        0
    }
}

pub(super) fn attach_mtp_model(model: &mut LlamaModel, cfg: &super::ServeConfig) -> Result<()> {
    if let Some(mp) = cfg.mtp_model.as_deref() {
        crate::mtp::nemochonk_sidecar::attach_mtp_sidecar(model, mp)?;
    }
    Ok(())
}
