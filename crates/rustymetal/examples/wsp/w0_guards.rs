//! Stock `W0` cumulative guard baseline capture and dual (step-delta + cumulative-`W0`) guard
//! evaluation shared across all three `rustymetal wsp edit` paths (standard dense/MoE, Inkling 2,
//! and `--kv-axioms`).

use super::common::{
    Budget, SparseRouterSeq, bounded_positions, eval_kl_and_nlls, eval_mean_nll,
    extract_router_sparse,
};
use super::inkling2_driver::RouterAnchorSnapshot;
use super::EditArgs;
use rustymetal::inkling2::{check_inkling2_router_drift_worst_slot, probe_inkling2_router_only};
use rustymetal::json::{self, Json};
use rustymetal::nn::{FeedForward, LlamaModel};
use rustymetal::wsp::{
    CANONICAL_DOMAIN_BUCKETS, CovCacheReader, DEFAULT_MAX_NLL_DRIFT, KvAxiomRecord,
    NullSpaceHyperparams, RouterDriftConfig, WeightEditSession, base_nll_drift_from_slices_t0,
    check_kl_guard_t0, check_ppl_guard_t0, check_predown_axiom_supported, moe_router_drift_t0,
    select_round_robin_bucket_indices,
};
use rustymetal::{Error, Result};
use std::path::Path;

/// Default cumulative KL ceiling `KL(W0 || W_k)` when `--max-cum-kl` is omitted and
/// `--max-kl <= 0.06`.
pub const DEFAULT_MAX_CUM_KL: f64 = 0.06;

/// Resolve effective `--max-cum-kl`: explicit flag if provided, otherwise `0.06` when
/// `max_kl <= 0.06` or `max_kl` when `max_kl > 0.06`.
pub fn resolve_max_cum_kl(max_kl: f64, explicit_max_cum_kl: Option<f64>) -> f64 {
    explicit_max_cum_kl.unwrap_or_else(|| max_kl.max(DEFAULT_MAX_CUM_KL))
}

/// Step-delta (`W_{k-1}`) and cumulative (`W0`) guard metrics reported in `edits.json`.
#[derive(Clone, Debug, Default)]
pub struct DualGuardMetrics {
    pub last_kl: f64,
    pub last_cum_kl: f64,
    pub last_ppl_rel: Option<f64>,
    pub last_cum_ppl_rel: Option<f64>,
    pub last_nll_drift: Option<f64>,
    pub last_cum_nll_drift: Option<f64>,
    pub last_router_passed: Option<bool>,
    pub last_cum_router_passed: Option<bool>,
    pub accepted_any: bool,
}

/// Outcome of a single dual (step-delta + cumulative-`W0`) KL and NLL-drift check.
#[derive(Clone, Debug)]
pub struct DualKlNllCheck {
    pub step_kl: f64,
    pub cum_kl: f64,
    pub step_nll_drift: Option<f64>,
    pub cum_nll_drift: Option<f64>,
    pub passed: bool,
}

impl DualKlNllCheck {
    pub fn record_into(&self, metrics: &mut DualGuardMetrics) {
        metrics.last_kl = self.step_kl;
        metrics.last_cum_kl = self.cum_kl;
        if let Some(d) = self.step_nll_drift {
            metrics.last_nll_drift = Some(d);
        }
        if let Some(d) = self.cum_nll_drift {
            metrics.last_cum_nll_drift = Some(d);
        }
    }
}

/// Check both step-delta (`W_{k-1}`) and cumulative (`W0`) KL + NLL-drift guards on the same
/// candidate `(edit_logits, edit_seq_nlls)` evaluation.
///
/// When `w0_logits_nlls` is `None` (no prior session/patch; `W0 == W_{k-1}`), cumulative metrics
/// mirror step metrics with zero extra forward passes while still honoring `max_cum_kl`.
#[allow(clippy::too_many_arguments)]
pub fn check_dual_kl_and_nll(
    step_logits: &[f32],
    step_seq_nlls: &[f64],
    w0_logits_nlls: Option<(&[f32], &[f64])>,
    edit_logits: &[f32],
    edit_seq_nlls: &[f64],
    max_kl: f64,
    max_cum_kl: f64,
    max_nll_drift: f64,
) -> Result<DualKlNllCheck> {
    let step_kl = check_kl_guard_t0(step_logits, edit_logits, max_kl)?;
    let (cum_kl, cum_kl_passed) = match w0_logits_nlls {
        Some((w0_l, _)) => {
            let r = check_kl_guard_t0(w0_l, edit_logits, max_cum_kl)?;
            (r.kl, r.passed)
        }
        None => {
            if !max_cum_kl.is_finite() || max_cum_kl < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "check_kl_guard_t0: max_kl must be finite and >= 0, got {max_cum_kl}"
                )));
            }
            (step_kl.kl, step_kl.kl.is_finite() && step_kl.kl <= max_cum_kl)
        }
    };

    let (step_nll_drift, step_nll_ok) =
        if step_seq_nlls.len() >= 2 && edit_seq_nlls.len() == step_seq_nlls.len() {
            let mid = step_seq_nlls.len() / 2;
            let nd = base_nll_drift_from_slices_t0(
                &step_seq_nlls[..mid],
                &step_seq_nlls[mid..],
                &edit_seq_nlls[..mid],
                &edit_seq_nlls[mid..],
                max_nll_drift,
            )?;
            (Some(nd.dd_nll), nd.passed)
        } else {
            (None, true)
        };

    let (cum_nll_drift, cum_nll_ok) = match w0_logits_nlls {
        Some((_, w0_nlls)) => {
            if w0_nlls.len() >= 2 && edit_seq_nlls.len() == w0_nlls.len() {
                let mid = w0_nlls.len() / 2;
                let nd = base_nll_drift_from_slices_t0(
                    &w0_nlls[..mid],
                    &w0_nlls[mid..],
                    &edit_seq_nlls[..mid],
                    &edit_seq_nlls[mid..],
                    max_nll_drift,
                )?;
                (Some(nd.dd_nll), nd.passed)
            } else {
                (None, true)
            }
        }
        None => (step_nll_drift, step_nll_ok),
    };

    Ok(DualKlNllCheck {
        step_kl: step_kl.kl,
        cum_kl,
        step_nll_drift,
        cum_nll_drift,
        passed: step_kl.passed && cum_kl_passed && step_nll_ok && cum_nll_ok,
    })
}

/// Check both step-delta (`W_{k-1}`) and cumulative (`W0`) relative PPL guards.
pub fn check_dual_ppl(
    step_base_nll: f64,
    w0_base_nll: Option<f64>,
    edit_mean_nll: f64,
    max_rel_change: f64,
    metrics: &mut DualGuardMetrics,
) -> Result<bool> {
    let step_pr = check_ppl_guard_t0(step_base_nll, edit_mean_nll, max_rel_change)?;
    metrics.last_ppl_rel = Some(step_pr.rel_change);
    let cum_passed = match w0_base_nll {
        Some(w0_nll) => {
            let cum_pr = check_ppl_guard_t0(w0_nll, edit_mean_nll, max_rel_change)?;
            metrics.last_cum_ppl_rel = Some(cum_pr.rel_change);
            cum_pr.passed
        }
        None => {
            metrics.last_cum_ppl_rel = Some(step_pr.rel_change);
            step_pr.passed
        }
    };
    Ok(step_pr.passed && cum_passed)
}

/// Check both step-delta (`W_{k-1}`) and cumulative (`W0`) MoE router drift on standard/Gemma 4.
pub fn check_dual_moe_router(
    step_base: &SparseRouterSeq,
    w0_base: Option<&SparseRouterSeq>,
    edit_router: &SparseRouterSeq,
    cfg: &RouterDriftConfig,
) -> Result<(bool, bool)> {
    let step_ok = moe_router_drift_t0(step_base, edit_router)?.passes(cfg)?;
    let cum_ok = match w0_base {
        Some(w0_r) => moe_router_drift_t0(w0_r, edit_router)?.passes(cfg)?,
        None => step_ok,
    };
    Ok((step_ok, cum_ok))
}

/// Check both step-delta (`W_{k-1}`) and cumulative (`W0`) worst-slot router drift on Inkling 2.
pub fn check_dual_inkling2_router(
    step_slots: &[SparseRouterSeq],
    w0_slots: Option<&[SparseRouterSeq]>,
    edit_slots: &[SparseRouterSeq],
    cfg: &RouterDriftConfig,
) -> Result<(bool, bool)> {
    let step_ok = check_inkling2_router_drift_worst_slot(step_slots, edit_slots, cfg)?.passed;
    let cum_ok = match w0_slots {
        Some(w0_s) => check_inkling2_router_drift_worst_slot(w0_s, edit_slots, cfg)?.passed,
        None => step_ok,
    };
    Ok((step_ok, cum_ok))
}

/// Build the backwards-compatible `edits.json` `"guards"` object with cumulative `W0` metrics.
pub fn guards_json(metrics: &DualGuardMetrics, max_kl: f64, max_cum_kl: f64) -> Json {
    Json::Object(vec![
        ("kl".into(), Json::from_f64(metrics.last_kl).unwrap_or(Json::Null)),
        ("max_kl".into(), Json::from_f64(max_kl).unwrap_or(Json::Null)),
        ("cum_w0_kl".into(), Json::from_f64(metrics.last_cum_kl).unwrap_or(Json::Null)),
        ("max_cum_kl".into(), Json::from_f64(max_cum_kl).unwrap_or(Json::Null)),
        (
            "ppl_rel".into(),
            metrics
                .last_ppl_rel
                .and_then(Json::from_f64)
                .unwrap_or_else(|| Json::String("skipped".into())),
        ),
        (
            "cum_w0_ppl_rel".into(),
            metrics
                .last_cum_ppl_rel
                .and_then(Json::from_f64)
                .unwrap_or_else(|| Json::String("skipped".into())),
        ),
        ("router_passed".into(), metrics.last_router_passed.map_or(Json::Null, Json::Bool)),
        (
            "cum_w0_router_passed".into(),
            metrics.last_cum_router_passed.map_or(Json::Null, Json::Bool),
        ),
        (
            "base_nll_drift".into(),
            metrics
                .last_nll_drift
                .and_then(Json::from_f64)
                .unwrap_or_else(|| Json::String("skipped".into())),
        ),
        (
            "cum_w0_nll_drift".into(),
            metrics
                .last_cum_nll_drift
                .and_then(Json::from_f64)
                .unwrap_or_else(|| Json::String("skipped".into())),
        ),
        ("accepted".into(), Json::Bool(metrics.accepted_any)),
    ])
}

/// Whether physical layer `layer` on a non-Inkling-2 model has an MoE router tapped by
/// `mlp_activations_at`.
pub fn layer_has_moe_router(model: &LlamaModel, layer: usize) -> bool {
    if let Some(g4) = &model.gemma4 {
        g4.layers.get(layer).is_some_and(|l| l.moe.is_some())
    } else {
        model.layers.get(layer).is_some_and(|l| matches!(l.mlp, FeedForward::Moe(_)))
    }
}

/// Unedited stock `W0` guard baseline for `--contrastive-spans` (standard dense/MoE & Inkling 2).
pub struct W0ContrastiveBaseline {
    pub logits: Vec<f32>,
    pub seq_nlls: Vec<f64>,
    pub ppl_nll: Option<f64>,
    pub moe_router: Option<SparseRouterSeq>,
    pub inkling2_routers: Vec<RouterAnchorSnapshot>,
    pub forwards_used: usize,
}

impl W0ContrastiveBaseline {
    pub fn find_inkling2_router(
        &self,
        seq: &[u32],
        positions: &[usize],
    ) -> Option<&[SparseRouterSeq]> {
        self.inkling2_routers
            .iter()
            .find(|a| a.seq.as_slice() == seq && a.positions.as_slice() == positions)
            .map(|a| a.slots.as_slice())
    }
}

/// Capture stock `W0` guard baselines BEFORE replaying prior `--session-state` or `--wsp-patch`.
/// Returns `Ok(None)` if the forward budget is exhausted before capture completes.
pub fn capture_w0_contrastive_baseline(
    model: &LlamaModel,
    args: &EditArgs,
    target_layer: usize,
    corpus_ids: Option<&[u32]>,
    budget: &mut Budget,
) -> Result<Option<W0ContrastiveBaseline>> {
    let used_before = budget.used;
    let ref_rec = &args.contrastive_records[0];
    let kl_anchor = ref_rec.kl_anchor();
    if !budget.take(1) {
        return Ok(None);
    }
    let (logits, seq_nlls) = eval_kl_and_nlls(model, ref_rec.pos_tokens(), kl_anchor)?;
    let ppl_nll = match corpus_ids {
        Some(c) => {
            if !budget.take(1) {
                return Ok(None);
            }
            Some(eval_mean_nll(model, c)?)
        }
        None => None,
    };

    let mut moe_router = None;
    let mut inkling2_routers: Vec<RouterAnchorSnapshot> = Vec::new();
    if model.inkling2.is_some() {
        let mut anchor_indices = vec![0usize];
        if args.has_domain_buckets {
            let bucket_refs: Vec<Option<&str>> = args
                .contrastive_records
                .iter()
                .map(|r| r.domain_bucket.as_deref())
                .collect();
            let rr = select_round_robin_bucket_indices(&bucket_refs, 1)?;
            if let Some(&first_rr) = rr.first()
                && first_rr != 0
            {
                anchor_indices.push(first_rr);
            }
        }
        for ri in anchor_indices {
            let rec = &args.contrastive_records[ri];
            let neg_pos = bounded_positions(rec.neg_span.0, rec.neg_span.1);
            if neg_pos.is_empty()
                || inkling2_routers
                    .iter()
                    .any(|a| a.seq.as_slice() == rec.neg_tokens() && a.positions == neg_pos)
            {
                continue;
            }
            if !budget.take(1) {
                return Ok(None);
            }
            let slots = probe_inkling2_router_only(model, rec.neg_tokens(), &neg_pos)?;
            inkling2_routers.push(RouterAnchorSnapshot {
                seq: rec.neg_tokens().to_vec(),
                positions: neg_pos,
                slots,
            });
        }
    } else if layer_has_moe_router(model, target_layer) {
        let neg_pos = bounded_positions(ref_rec.neg_span.0, ref_rec.neg_span.1);
        if !neg_pos.is_empty() {
            if !budget.take(1) {
                return Ok(None);
            }
            let taps = rustymetal::wsp::probe_mlp_activations(model,
                ref_rec.neg_tokens(),
                &[target_layer],
                Some(&neg_pos),
                args.layer_chunk,
            )?;
            moe_router = extract_router_sparse(&taps[0])?;
        }
    }

    rustymetal::alloc::clear_cache();
    Ok(Some(W0ContrastiveBaseline {
        logits,
        seq_nlls,
        ppl_nll,
        moe_router,
        inkling2_routers,
        forwards_used: budget.used.saturating_sub(used_before),
    }))
}

pub type KlBaseline = (Vec<u32>, usize, Vec<f32>, Vec<f64>);
pub type RouterBaseline = (usize, Vec<u32>, usize, SparseRouterSeq);

/// Unedited stock `W0` guard baseline for Regime-2 `--kv-axioms`.
pub struct W0KvAxiomsBaseline {
    pub kl_baselines: Vec<KlBaseline>,
    pub ppl_nll: Option<f64>,
    pub router_baselines: Vec<RouterBaseline>,
}

impl W0KvAxiomsBaseline {
    pub fn find_router(
        &self,
        layer: usize,
        prompt_tokens: &[u32],
        key_pos: usize,
    ) -> Option<&SparseRouterSeq> {
        self.router_baselines
            .iter()
            .find(|(l, toks, pos, _)| *l == layer && *pos == key_pos && toks.as_slice() == prompt_tokens)
            .map(|(_, _, _, r)| r)
    }
}

/// Capture KL/NLL baselines deduplicated by `(prompt_tokens, key_pos)` across `axioms`.
/// Returns `Ok(None)` if `budget` is exhausted before capture completes.
pub fn capture_kv_axioms_kl_baselines(
    model: &LlamaModel,
    axioms: &[KvAxiomRecord],
    budget: &mut Budget,
) -> Result<Option<Vec<KlBaseline>>> {
    let mut kl_baselines: Vec<KlBaseline> = Vec::new();
    for ax in axioms {
        if kl_baselines
            .iter()
            .any(|(toks, pos, _, _)| *pos == ax.key_pos && toks == &ax.prompt_tokens)
        {
            continue;
        }
        if !budget.take(1) {
            return Ok(None);
        }
        let (bl, bn) = eval_kl_and_nlls(model, &ax.prompt_tokens, ax.key_pos)?;
        kl_baselines.push((ax.prompt_tokens.clone(), ax.key_pos, bl, bn));
    }
    Ok(Some(kl_baselines))
}

/// Capture MoE router baselines deduplicated by `(layer, prompt_tokens, key_pos)` across all
/// MoE layers referenced in `axioms`. Returns `Ok(None)` if `budget` is exhausted.
pub fn capture_kv_axioms_router_baselines(
    model: &LlamaModel,
    axioms: &[KvAxiomRecord],
    budget: &mut Budget,
) -> Result<Option<Vec<RouterBaseline>>> {
    let mut router_baselines: Vec<RouterBaseline> = Vec::new();
    for ax in axioms {
        if !layer_has_moe_router(model, ax.layer) {
            continue;
        }
        if router_baselines
            .iter()
            .any(|(l, toks, pos, _)| *l == ax.layer && *pos == ax.key_pos && toks == &ax.prompt_tokens)
        {
            continue;
        }
        if !budget.take(1) {
            return Ok(None);
        }
        let taps = rustymetal::wsp::probe_mlp_activations(model, &ax.prompt_tokens, &[ax.layer], Some(&[ax.key_pos]), 1)?;
        if let Some(r_seq) = extract_router_sparse(&taps[0])? {
            router_baselines.push((ax.layer, ax.prompt_tokens.clone(), ax.key_pos, r_seq));
        }
    }
    Ok(Some(router_baselines))
}

/// Refresh step (`W_{k-1}`) KL/NLL and optional corpus PPL baselines from the newly committed
/// weights after a `--kv-axioms` group commits, leaving stock `W0` baselines untouched.
/// Returns `Ok(false)` (without modifying baselines) if `budget` cannot cover the refresh.
pub fn refresh_kv_axioms_step_baselines(
    model: &LlamaModel,
    kl_baselines: &mut [KlBaseline],
    corpus_ids: Option<&[u32]>,
    base_ppl_nll: &mut Option<f64>,
    budget: &mut Budget,
) -> Result<bool> {
    let ppl_corpus = base_ppl_nll.and(corpus_ids);
    let cost = kl_baselines.len() + usize::from(ppl_corpus.is_some());
    if !budget.take(cost) {
        return Ok(false);
    }
    for (prompt_tokens, key_pos, base_logits, base_seq_nlls) in kl_baselines.iter_mut() {
        let (nl, nn) = eval_kl_and_nlls(model, prompt_tokens, *key_pos)?;
        *base_logits = nl;
        *base_seq_nlls = nn;
    }
    if let Some(c) = ppl_corpus {
        *base_ppl_nll = Some(eval_mean_nll(model, c)?);
    }
    Ok(true)
}

/// Anchor stock `W0` baselines on a fresh multi-group `--kv-axioms` run before group 0 mutates
/// weights by reusing the pre-group-0 KL/NLL and PPL captures and capturing deduplicated MoE
/// router baselines. Returns `Ok(None)` if `budget` is exhausted during router capture.
pub fn capture_fresh_w0_kv_axioms_baseline(
    model: &LlamaModel,
    axioms: &[KvAxiomRecord],
    kl_baselines: &[KlBaseline],
    base_ppl_nll: Option<f64>,
    budget: &mut Budget,
) -> Result<Option<W0KvAxiomsBaseline>> {
    let Some(router_baselines) = capture_kv_axioms_router_baselines(model, axioms, budget)? else {
        return Ok(None);
    };
    Ok(Some(W0KvAxiomsBaseline {
        kl_baselines: kl_baselines.to_vec(),
        ppl_nll: base_ppl_nll,
        router_baselines,
    }))
}

pub fn check_qwen4_axiom_deltas(model: &LlamaModel, axioms: &[KvAxiomRecord]) -> Result<()> {
    if model.qwen4.is_some() && axioms.iter().any(|ax| ax.v_delta_f64.is_none()) {
        return Err(Error::Unsupported(
            "wsp-nullspace: Qwen4 axioms require explicit v_delta_f64_bits_hex in pre-hc_combine expert-output space".into(),
        ));
    }
    Ok(())
}

/// Read-only preflight validation shared before `W0` capture and inside `run_kv_axioms_edit`.
pub fn preflight_kv_axioms(
    model: &LlamaModel,
    cov_path: &Path,
    axioms: &[KvAxiomRecord],
    hp: &NullSpaceHyperparams,
) -> Result<CovCacheReader> {
    check_predown_axiom_supported(model)?;
    check_qwen4_axiom_deltas(model, axioms)?;
    hp.validate()?;
    let cov = CovCacheReader::open(cov_path)?;
    let w0_sha = model
        .w0_identity()
        .ok_or_else(|| Error::Unsupported(rustymetal::wsp::MISSING_W0_IDENTITY_ERR.into()))?
        .w0_sha256
        .as_str();
    cov.verify_w0_sha256(w0_sha)?;
    for ax in axioms {
        if ax.layer >= model.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "wsp-nullspace: layer {} out of range for model with {} layers",
                ax.layer,
                model.layers.len()
            )));
        }
    }
    Ok(cov)
}

/// Capture stock `W0` guard baselines for `--kv-axioms` BEFORE replaying prior state/patch.
/// Returns `Ok(None)` if the forward budget is exhausted before capture completes.
pub fn capture_w0_kv_axioms_baseline(
    model: &LlamaModel,
    cov_path: &Path,
    axioms: &[KvAxiomRecord],
    hp: &NullSpaceHyperparams,
    corpus_ids: Option<&[u32]>,
    budget: &mut Budget,
) -> Result<Option<W0KvAxiomsBaseline>> {
    let _ = preflight_kv_axioms(model, cov_path, axioms, hp)?;

    let Some(kl_baselines) = capture_kv_axioms_kl_baselines(model, axioms, budget)? else {
        return Ok(None);
    };

    let ppl_nll = match corpus_ids {
        Some(c) => {
            if !budget.take(1) {
                return Ok(None);
            }
            Some(eval_mean_nll(model, c)?)
        }
        None => None,
    };

    let Some(router_baselines) = capture_kv_axioms_router_baselines(model, axioms, budget)? else {
        return Ok(None);
    };

    rustymetal::alloc::clear_cache();
    Ok(Some(W0KvAxiomsBaseline { kl_baselines, ppl_nll, router_baselines }))
}

/// Captured unedited stock `W0` baseline (present only when resuming `--session-state` or
/// overlaying `--wsp-patch`).
pub enum W0Baseline {
    None,
    Incomplete,
    Contrastive(W0ContrastiveBaseline),
    KvAxioms(W0KvAxiomsBaseline),
}

impl W0Baseline {
    pub fn is_incomplete(&self) -> bool {
        matches!(self, Self::Incomplete)
    }

    pub fn contrastive(&self) -> Option<&W0ContrastiveBaseline> {
        match self {
            Self::Contrastive(b) => Some(b),
            _ => None,
        }
    }

    pub fn kv_axioms(&self) -> Option<&W0KvAxiomsBaseline> {
        match self {
            Self::KvAxioms(b) => Some(b),
            _ => None,
        }
    }
}

/// Capture stock `W0` baselines BEFORE replaying prior `--session-state` or `--wsp-patch`.
/// Runs zero forward passes when neither an existing `--session-state` nor an existing
/// `--wsp-patch` is present.
pub fn capture_w0_baseline_if_prior(
    model: &LlamaModel,
    args: &EditArgs,
    target_layer: usize,
    corpus_ids: Option<&[u32]>,
    budget: &mut Budget,
) -> Result<W0Baseline> {
    let has_prior_edits = args.wsp_patch.as_deref().is_some_and(Path::exists)
        || args.session_state.as_deref().is_some_and(Path::exists);
    if !has_prior_edits {
        return Ok(W0Baseline::None);
    }
    if !args.kv_axiom_records.is_empty() {
        let cov_p = args
            .load_cov
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("--kv-axioms requires --load-cov <path.cov>".into()))?;
        return Ok(
            match capture_w0_kv_axioms_baseline(
                model,
                cov_p,
                &args.kv_axiom_records,
                &args.nullspace_hp,
                corpus_ids,
                budget,
            )? {
                Some(b) => W0Baseline::KvAxioms(b),
                None => W0Baseline::Incomplete,
            },
        );
    }
    Ok(
        match capture_w0_contrastive_baseline(model, args, target_layer, corpus_ids, budget)? {
            Some(b) => W0Baseline::Contrastive(b),
            None => W0Baseline::Incomplete,
        },
    )
}

/// Build the deterministic `edits.json` report document for `wsp edit`.
#[allow(clippy::too_many_arguments)]
pub fn build_edit_report_json(
    args: &EditArgs,
    session: &WeightEditSession,
    target_layer: usize,
    contrastive_records_used: usize,
    protect_records_used: usize,
    eff_min_domain_consistency: Option<f64>,
    protected_seeded: usize,
    forwards_used: usize,
    eff_top_cols: usize,
    metrics: &DualGuardMetrics,
) -> Result<Json> {
    let session_doc = json::parse(&session.edits_json())?;
    let top_ops = session_doc.get("ops").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let top_targets =
        session_doc.get("targets").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let top_applied =
        session_doc.get("applied").cloned().unwrap_or_else(|| Json::Array(Vec::new()));
    let domain_buckets_json = if args.has_domain_buckets {
        Json::Array(
            CANONICAL_DOMAIN_BUCKETS
                .iter()
                .map(|&b| Json::String(b.into()))
                .collect(),
        )
    } else {
        Json::Array(Vec::new())
    };
    let schema_ver = session_doc
        .get("schema_version")
        .and_then(Json::as_u64)
        .unwrap_or(2);
    Ok(Json::Object(vec![
        ("schema_version".into(), Json::from_u64(schema_ver)),
        ("model".into(), Json::String(args.model.display().to_string())),
        (
            "contrastive_spans".into(),
            args.contrastive_spans
                .as_ref()
                .map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        (
            "protect_spans".into(),
            args.protect_spans
                .as_ref()
                .map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        ("target_layer".into(), Json::from_u64(target_layer as u64)),
        (
            "contrastive_records_used".into(),
            Json::from_u64(contrastive_records_used as u64),
        ),
        (
            "contrastive_records_total".into(),
            Json::from_u64(args.contrastive_records.len() as u64),
        ),
        ("protect_records_used".into(), Json::from_u64(protect_records_used as u64)),
        (
            "protect_records_total".into(),
            Json::from_u64(args.protect_records.as_ref().map_or(0, Vec::len) as u64),
        ),
        ("domain_buckets_evaluated".into(), domain_buckets_json),
        (
            "min_domain_consistency".into(),
            eff_min_domain_consistency
                .and_then(Json::from_f64)
                .unwrap_or(Json::Null),
        ),
        ("protected_directions_seeded".into(), Json::from_u64(protected_seeded as u64)),
        ("seed".into(), Json::from_u64(args.seed)),
        ("budget".into(), Json::from_u64(args.budget as u64)),
        ("forwards_used".into(), Json::from_u64(forwards_used as u64)),
        ("top_cols".into(), Json::from_u64(eff_top_cols as u64)),
        ("max_kl".into(), Json::from_f64(args.max_kl).unwrap_or(Json::Null)),
        ("max_cum_kl".into(), Json::from_f64(args.max_cum_kl).unwrap_or(Json::Null)),
        ("max_nll_drift".into(), Json::from_f64(DEFAULT_MAX_NLL_DRIFT).unwrap_or(Json::Null)),
        ("guards".into(), guards_json(metrics, args.max_kl, args.max_cum_kl)),
        ("targets".into(), top_targets),
        ("applied".into(), top_applied),
        ("ops".into(), top_ops),
        ("session".into(), session_doc),
    ]))
}
