//! Closed-book recall exam (`extent exam`, greedy `temp = 0, seed = 0, Exact`, exit `0 | 20`)
//! and T0 host `f64` Core-drift guard evaluation (`approved-spec.md` §§0, 1, 5, 6;
//! `docs/FP_CONTRACT_EXTENT.md`).

use super::forward::{OpenLayerParams, forward_with_extent_overlay};
use super::receipt::{EXIT_EXAM_FAILED, EXIT_OK, ExamReceipt, PerDocExamScore};
use super::staging::StagingDir;
use super::study::{ensure_exact_mode, load_open_weights_safetensors};
use super::open_nofollow_regular;
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Dtype, Error, Result};
use reference::kl::{kl_divergence_logits_t0, log_softmax_t0, moe_router_drift_t0, ppl_from_mean_nll_t0};
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

pub const DEFAULT_MIN_DOC_RECALL: f64 = 0.80;
pub const DEFAULT_MIN_EXAM_SCORE: f64 = 0.85;
pub const DEFAULT_MAX_KL: f64 = 0.08;
pub const DEFAULT_MAX_PPL_REL: f64 = 0.01;
pub const DEFAULT_MAX_ROUTER_TV: f64 = 0.10;
pub const DEFAULT_MIN_ROUTER_JACCARD: f64 = 0.80;

/// Thresholds for T0 Core-drift exit-30 guards (`approved-spec.md` §0).
/// Equality passes; `max_router_js` is advisory (`None`) unless explicitly passed via `--max-router-js`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreDriftThresholds {
    pub max_kl: f64,
    pub max_ppl_rel: f64,
    pub max_router_tv: f64,
    pub min_router_jaccard: f64,
    pub max_router_js: Option<f64>,
}

impl CoreDriftThresholds {
    /// Fail-closed validation rejecting `NaN` / non-finite / out-of-range drift thresholds so
    /// a `NaN` CLI flag can never silently disable exit-30 rollback.
    pub fn validate(&self) -> Result<()> {
        self.validate_for("step")
    }

    /// Same as [`Self::validate`], using `extent <cmd>:` as the diagnostic prefix.
    pub fn validate_for(&self, cmd: &str) -> Result<()> {
        if !self.max_kl.is_finite() || self.max_kl < 0.0 {
            return Err(Error::InvalidArgument(format!("extent {cmd}: --max-kl must be finite >= 0")));
        }
        if !self.max_ppl_rel.is_finite() || self.max_ppl_rel < 0.0 {
            return Err(Error::InvalidArgument(format!("extent {cmd}: --max-ppl-rel must be finite >= 0")));
        }
        if !self.max_router_tv.is_finite() || !(0.0..=1.0).contains(&self.max_router_tv) {
            return Err(Error::InvalidArgument(format!("extent {cmd}: --max-router-tv must be finite in [0, 1]")));
        }
        if !self.min_router_jaccard.is_finite() || !(0.0..=1.0).contains(&self.min_router_jaccard) {
            return Err(Error::InvalidArgument(format!("extent {cmd}: --min-router-jaccard must be finite in [0, 1]")));
        }
        if let Some(js) = self.max_router_js
            && (!js.is_finite() || js < 0.0)
        {
            return Err(Error::InvalidArgument(format!("extent {cmd}: --max-router-js must be finite >= 0")));
        }
        Ok(())
    }
}

impl Default for CoreDriftThresholds {
    fn default() -> Self {
        Self {
            max_kl: DEFAULT_MAX_KL,
            max_ppl_rel: DEFAULT_MAX_PPL_REL,
            max_router_tv: DEFAULT_MAX_ROUTER_TV,
            min_router_jaccard: DEFAULT_MIN_ROUTER_JACCARD,
            max_router_js: None,
        }
    }
}

/// Host T0 Core-drift metrics and breach list (empty = passed).
#[derive(Clone, Debug, PartialEq)]
pub struct CoreDriftReport {
    pub kl: f64,
    pub ppl_rel: f64,
    pub router_tv: f64,
    pub router_jaccard: f64,
    pub router_js: f64,
    pub breached_guards: Vec<String>,
}

/// Evaluate T0 host-`f64` Core-drift guards (`kl`, `ppl_rel`, `router_tv`, `router_jaccard`,
/// advisory `router_js`) comparing Core-only vs `[Core | Open]` on anchor probes.
pub fn evaluate_core_drift_t0(
    model: &LlamaModel,
    open_layers: &BTreeMap<usize, OpenLayerParams>,
    target_layers: &[usize],
    probe_tokens: &[Vec<u32>],
    cfg: &CoreDriftThresholds,
) -> Result<CoreDriftReport> {
    cfg.validate()?;
    if probe_tokens.is_empty() {
        return Err(Error::InvalidArgument("evaluate_core_drift_t0: empty probe set".into()));
    }
    let empty_ov = BTreeMap::new();
    let mut max_kl = 0.0_f64;
    let mut base_nll_sum = 0.0_f64;
    let mut cand_nll_sum = 0.0_f64;
    let mut nll_count = 0usize;
    let mut base_routes_all: Vec<Vec<(u16, f32)>> = Vec::new();
    let mut cand_routes_all: Vec<Vec<(u16, f32)>> = Vec::new();

    for toks in probe_tokens {
        if toks.len() < 2 {
            continue;
        }
        let inp = &toks[..toks.len() - 1];
        let (hb, caps_b, _) =
            forward_with_extent_overlay(model, inp, None, &empty_ov, target_layers, false)?;
        let (hc, caps_c, _) =
            forward_with_extent_overlay(model, inp, None, open_layers, target_layers, false)?;
        let lb = model
            .head_post()
            .apply(&model.try_head_linear()?.forward(&model.norm_hidden_for_logits(&hb)?)?)?
            .try_astype(Dtype::F32)?;
        let lc = model
            .head_post()
            .apply(&model.try_head_linear()?.forward(&model.norm_hidden_for_logits(&hc)?)?)?
            .try_astype(Dtype::F32)?;
        crate::eval(&[&lb, &lc])?;
        let v = lb.shape()[1];
        let lb_vec = lb.to_vec()?;
        let lc_vec = lc.to_vec()?;
        for pos in 0..inp.len() {
            let row_b = &lb_vec[pos * v..(pos + 1) * v];
            let row_c = &lc_vec[pos * v..(pos + 1) * v];
            let kl = kl_divergence_logits_t0(row_b, row_c).map_err(Error::InvalidArgument)?;
            if kl > max_kl {
                max_kl = kl;
            }
            let tgt = toks[pos + 1] as usize;
            if tgt < v {
                let lsb = log_softmax_t0(row_b);
                let lsc = log_softmax_t0(row_c);
                base_nll_sum += -lsb[tgt];
                cand_nll_sum += -lsc[tgt];
                nll_count += 1;
            }
        }
        for (cb, cc) in caps_b.iter().zip(&caps_c) {
            crate::eval(&[&cb.idx, &cb.weights_f32, &cc.idx, &cc.weights_f32])?;
            let bi = cb.idx.to_bits()?;
            let bw = cb.weights_f32.to_vec()?;
            let ci = cc.idx.to_bits()?;
            let cw = cc.weights_f32.to_vec()?;
            let k = cb.top_k;
            for pos in 0..inp.len() {
                let mut rb = Vec::with_capacity(k);
                let mut rc = Vec::with_capacity(k);
                for j in 0..k {
                    rb.push((u16::try_from(bi[pos * k + j]).map_err(|_| Error::InvalidArgument("expert id > u16::MAX".into()))?, bw[pos * k + j]));
                    rc.push((u16::try_from(ci[pos * k + j]).map_err(|_| Error::InvalidArgument("expert id > u16::MAX".into()))?, cw[pos * k + j]));
                }
                base_routes_all.push(rb);
                cand_routes_all.push(rc);
            }
        }
    }

    if nll_count == 0 {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let base_ppl = ppl_from_mean_nll_t0(base_nll_sum / (nll_count as f64))
        .map_err(Error::InvalidArgument)?;
    let cand_ppl = ppl_from_mean_nll_t0(cand_nll_sum / (nll_count as f64))
        .map_err(Error::InvalidArgument)?;
    let ppl_rel = (cand_ppl - base_ppl) / base_ppl;

    let (_toks, mean_jaccard, mean_tv, mean_js) = if !base_routes_all.is_empty() {
        moe_router_drift_t0(&base_routes_all, &cand_routes_all).map_err(Error::InvalidArgument)?
    } else {
        (0, 1.0, 0.0, 0.0)
    };

    let mut breached = Vec::new();
    if !max_kl.is_finite() || max_kl > cfg.max_kl {
        breached.push(format!("kl={max_kl:.6}>{}", cfg.max_kl));
    }
    if !ppl_rel.is_finite() || ppl_rel > cfg.max_ppl_rel {
        breached.push(format!("ppl_rel={ppl_rel:.6}>{}", cfg.max_ppl_rel));
    }
    if !mean_tv.is_finite() || mean_tv > cfg.max_router_tv {
        breached.push(format!("router_tv={mean_tv:.6}>{}", cfg.max_router_tv));
    }
    if !mean_jaccard.is_finite() || mean_jaccard < cfg.min_router_jaccard {
        breached.push(format!(
            "router_jaccard={mean_jaccard:.6}<{}",
            cfg.min_router_jaccard
        ));
    }
    if let Some(cap_js) = cfg.max_router_js
        && (!mean_js.is_finite() || mean_js > cap_js)
    {
        breached.push(format!("router_js={mean_js:.6}>{cap_js}"));
    }

    Ok(CoreDriftReport {
        kl: max_kl,
        ppl_rel,
        router_tv: mean_tv,
        router_jaccard: mean_jaccard,
        router_js: mean_js,
        breached_guards: breached,
    })
}

/// One closed-book recall exam probe loaded from `--probes <file.jsonl>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExamProbe {
    pub doc_id: String,
    pub prompt: String,
    pub expected: String,
    pub max_tokens: usize,
}

/// Parse `--probes <file.jsonl>` (`{"doc_id":"...","prompt":"...","expected":"..."}` per non-empty line).
pub fn parse_exam_probes_jsonl(path: &Path, default_max_tokens: usize) -> Result<Vec<ExamProbe>> {
    let mut f = open_nofollow_regular(path)?;
    let mut text = String::new();
    f.read_to_string(&mut text)
        .map_err(|e| Error::Io(format!("extent exam probes {}: {e}", path.display())))?;
    let mut probes = Vec::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let obj = json::parse(line).map_err(|e| {
            Error::Format(format!(
                "extent exam probes {} line {}: {e}",
                path.display(),
                lineno + 1
            ))
        })?;
        let req = |k: &str| {
            obj.get(k)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| {
                    Error::Format(format!(
                        "extent exam probes {} line {}: missing string field {k:?}",
                        path.display(),
                        lineno + 1
                    ))
                })
        };
        let max_tokens = obj
            .get("max_tokens")
            .and_then(Json::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(default_max_tokens);
        probes.push(ExamProbe {
            doc_id: req("doc_id")?,
            prompt: req("prompt")?,
            expected: req("expected")?,
            max_tokens,
        });
    }
    if probes.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "extent exam probes {}: file contains 0 probes",
            path.display()
        )));
    }
    Ok(probes)
}

/// Greedy decode (`temp = 0, seed = 0, ExecMode::Exact`) for one probe with optional staging overlay.
fn greedy_generate_exact(
    model: &LlamaModel,
    tokenizer: &Tokenizer,
    overlay: &BTreeMap<usize, OpenLayerParams>,
    prompt: &str,
    max_tokens: usize,
) -> Result<String> {
    let mut tokens = tokenizer.encode(prompt, true)?;
    if tokens.is_empty() {
        tokens.push(0);
    }
    let mut generated = Vec::with_capacity(max_tokens);
    let eos = tokenizer
        .chat_meta()
        .eos_token
        .as_deref()
        .and_then(|s| tokenizer.token_to_id(s));
    for _ in 0..max_tokens {
        let h = if overlay.is_empty() {
            model.hidden_states(&tokens)?
        } else {
            forward_with_extent_overlay(model, &tokens, None, overlay, &[], false)?.0
        };
        let last_row = h.try_slice(0, tokens.len() - 1, tokens.len())?;
        let logits = model
            .head_post()
            .apply(&model.try_head_linear()?.forward(&model.norm_hidden_for_logits(&last_row)?)?)?
            .try_astype(Dtype::F32)?;
        crate::eval(&[&logits])?;
        let row = logits.to_vec()?;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::InvalidArgument(
                    "extent step: non-finite router logit or lm_head logit".into(),
                ));
            }
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        if eos == Some(best_id) {
            break;
        }
        generated.push(best_id);
        tokens.push(best_id);
    }
    tokenizer.decode(&generated, true)
}

/// Score a set of exam probes deterministically (T0 host `f64`, greedy `temp=0, seed=0, Exact`).
/// Returns `(ExamReceipt, optional_exit_20_stderr_message)`.
#[allow(clippy::too_many_arguments)]
pub fn run_extent_exam(
    model: &LlamaModel,
    tokenizer: &Tokenizer,
    workspace_dir: Option<&Path>,
    extent_id_override: Option<&str>,
    probes: &[ExamProbe],
    min_doc_recall: f64,
    min_exam_score: f64,
) -> Result<(ExamReceipt, Option<String>)> {
    ensure_exact_mode(model, "exam")?;
    if !min_doc_recall.is_finite() || !(0.0..=1.0).contains(&min_doc_recall) {
        return Err(Error::InvalidArgument("extent exam: min_doc_recall must be in [0, 1]".into()));
    }
    if !min_exam_score.is_finite() || !(0.0..=1.0).contains(&min_exam_score) {
        return Err(Error::InvalidArgument("extent exam: min_exam_score must be in [0, 1]".into()));
    }

    let mut staging_opt = match workspace_dir {
        Some(dir) => Some(StagingDir::open_exclusive(dir)?.0),
        None => None,
    };
    let overlay = match staging_opt.as_ref() {
        Some(st) => {
            let wp = st.dir.join(&st.manifest.weights_file);
            load_open_weights_safetensors(&wp, &st.manifest, model.device)?
        }
        None => BTreeMap::new(),
    };
    let extent_id = staging_opt
        .as_ref()
        .map(|s| s.manifest.extent_id.clone())
        .or_else(|| extent_id_override.map(str::to_owned))
        .unwrap_or_else(|| "mounted".to_owned());

    let mut doc_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_hits = 0usize;
    for probe in probes {
        let out = greedy_generate_exact(model, tokenizer, &overlay, &probe.prompt, probe.max_tokens)?;
        let hit = out
            .to_ascii_lowercase()
            .contains(&probe.expected.trim().to_ascii_lowercase());
        let entry = doc_counts.entry(probe.doc_id.clone()).or_insert((0, 0));
        entry.1 += 1;
        if hit {
            entry.0 += 1;
            total_hits += 1;
        }
    }

    let mut per_doc = Vec::with_capacity(doc_counts.len());
    let mut failing_doc_ids = Vec::new();
    let mut docs_passed = 0usize;
    for (doc_id, (hits, total)) in doc_counts {
        let score = if total > 0 { (hits as f64) / (total as f64) } else { 0.0 };
        if score >= min_doc_recall {
            docs_passed += 1;
        } else {
            failing_doc_ids.push(doc_id.clone());
        }
        per_doc.push(PerDocExamScore { doc_id, score, hits, total });
    }
    let exam_score = if probes.is_empty() {
        0.0
    } else {
        (total_hits as f64) / (probes.len() as f64)
    };
    let passed = exam_score >= min_exam_score && failing_doc_ids.is_empty();

    if let Some(ref mut st) = staging_opt {
        let mut next = st.manifest.clone();
        next.exam_step_seq = Some(next.step_seq);
        next.exam_passed = passed;
        next.exam_score = Some(exam_score as f32);
        st.commit_manifest(next)?;
    }

    let (status, exit_code, stderr_msg) = if passed {
        ("pass".to_owned(), EXIT_OK, None)
    } else {
        let msg = if exam_score < min_exam_score {
            format!(
                "extent exam failed: score {exam_score:.4} < {min_exam_score:.4} (failing_doc_ids=[{}])",
                failing_doc_ids.join(", ")
            )
        } else {
            format!(
                "extent exam failed: score {exam_score:.4} >= {min_exam_score:.4} but per-doc recall < {min_doc_recall:.4} (failing_doc_ids=[{}])",
                failing_doc_ids.join(", ")
            )
        };
        ("fail".to_owned(), EXIT_EXAM_FAILED, Some(msg))
    };

    Ok((
        ExamReceipt {
            status,
            exit_code,
            extent_id,
            exam_score,
            min_exam_score,
            min_doc_recall,
            docs_passed,
            docs_total: per_doc.len(),
            failing_doc_ids,
            per_doc,
        },
        stderr_msg,
    ))
}
