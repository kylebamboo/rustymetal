//! Path 1 Addendum library primitives (`docs/FP_CONTRACT_WSP.md` §12.4):
//! - Span-only T0 MoE expert specificity scoring (`ε = 0x1p-20`)
//! - Associative depth window (`--layer-range`) and mid-layer logit-lens / `IGD` audit (`probe-depth`)
//! - Gate-weighted residual perturbation splitting (`wsp implant`)
//! - Collision-guarded PLE N-gram row selection (`PleAddressResolver`)

use super::guards::log_softmax_t0;
use super::miner::LabeledContrastiveSpan;
use crate::json::Json;
use crate::nn::LlamaModel;
use crate::ple_store::{AddressingScheme, PleAddressResolver};
use crate::qwen4::PleConfig;
use crate::steer::MlpActivationKind;
use crate::{Dtype, Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Exact binary power-of-two specificity denominator floor (`2^-20 = 0x1p-20`).
pub const SPECIFICITY_EPS: f64 = f64::from_bits(0x3eb0_0000_0000_0000);

/// Default `IGD` gag-order warning threshold (`0.5` nats).
pub const DEFAULT_IGD_WARN_THRESHOLD: f64 = 0.5;

/// JSON format tag for `rustymetal wsp probe-depth`.
pub const PROBE_DEPTH_JSON_FORMAT: &str = "rustymetal.wsp.probe_depth/1";

/// Default associative depth window `(start, end)` (`half-open`) for `wsp unlearn`:
/// `start = (L * 2) / 5`, `end = (L * 3 + 3) / 4`.
pub fn default_unlearn_layer_range(num_layers: usize) -> (usize, usize) {
    if num_layers == 0 {
        return (0, 0);
    }
    let start = (num_layers * 2) / 5;
    let end = (num_layers * 3).div_ceil(4);
    let end = end.min(num_layers).max(start + 1).min(num_layers);
    (start.min(end.saturating_sub(1)), end)
}

/// Parse and validate `--layer-range <start>..<end>` (half-open `0 <= start < end <= num_layers`).
pub fn parse_unlearn_layer_range(spec: &str, num_layers: usize) -> Result<(usize, usize)> {
    let Some((a_str, b_str)) = spec.split_once("..") else {
        return Err(Error::InvalidArgument(format!(
            "wsp-unlearn: --layer-range {spec} is outside 0..{num_layers}"
        )));
    };
    let (Ok(a), Ok(b)) = (a_str.trim().parse::<usize>(), b_str.trim().parse::<usize>()) else {
        return Err(Error::InvalidArgument(format!(
            "wsp-unlearn: --layer-range {spec} is outside 0..{num_layers}"
        )));
    };
    if a >= b || b > num_layers {
        return Err(Error::InvalidArgument(format!(
            "wsp-unlearn: --layer-range {a}..{b} is outside 0..{num_layers}"
        )));
    }
    Ok((a, b))
}

/// Default mid-layer logit-lens window (`L / 2 .. (7 * L + 9) / 10`, half-open).
pub fn default_probe_depth_layers(num_layers: usize) -> Vec<usize> {
    if num_layers == 0 {
        return Vec::new();
    }
    let start = num_layers / 2;
    let end = (7 * num_layers).div_ceil(10).min(num_layers).max(start + 1);
    (start..end).collect()
}

/// Per-expert T0 span-only specificity score at one MoE layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertSpecificity {
    pub expert: usize,
    pub mean_forget: f64,
    pub mean_retain: f64,
    pub ratio: f64,
}

/// Pure T0 `f64` specificity scorer over pre-extracted `(expert_id, router_weight)` rows:
/// `acc += f64::from(w)` in ascending token then slot order; `mean = acc * (1.0 / N)` once;
/// `ratio = mean_f / (mean_r + 0x1p-20)`; keep iff `ratio > 1.0 && finite`; order `total_cmp`
/// desc then `expert` asc.
pub fn compute_expert_specificity_t0(
    num_experts: usize,
    forget_rows: &[Vec<(u16, f32)>],
    retain_rows: &[Vec<(u16, f32)>],
    layer: usize,
) -> Result<Vec<ExpertSpecificity>> {
    if forget_rows.is_empty() || retain_rows.is_empty() {
        return Err(Error::InvalidArgument("wsp-unlearn: no span tokens".into()));
    }
    let mut acc_f = vec![0.0_f64; num_experts];
    let mut acc_r = vec![0.0_f64; num_experts];

    for (tok_idx, slots) in forget_rows.iter().enumerate() {
        for (s_idx, &(e_u16, w)) in slots.iter().enumerate() {
            if !w.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-unlearn: non-finite router weight at layer {layer} record 0 token {tok_idx} slot {s_idx}"
                )));
            }
            let e = usize::from(e_u16);
            if e < num_experts {
                acc_f[e] += f64::from(w);
            }
        }
    }
    for (tok_idx, slots) in retain_rows.iter().enumerate() {
        for (s_idx, &(e_u16, w)) in slots.iter().enumerate() {
            if !w.is_finite() {
                return Err(Error::Format(format!(
                    "wsp-unlearn: non-finite router weight at layer {layer} record 0 token {tok_idx} slot {s_idx}"
                )));
            }
            let e = usize::from(e_u16);
            if e < num_experts {
                acc_r[e] += f64::from(w);
            }
        }
    }

    let inv_f = 1.0_f64 / (forget_rows.len() as f64);
    let inv_r = 1.0_f64 / (retain_rows.len() as f64);
    let mut out = Vec::new();
    for e in 0..num_experts {
        let mean_forget = acc_f[e] * inv_f;
        let mean_retain = acc_r[e] * inv_r;
        let ratio = mean_forget / (mean_retain + SPECIFICITY_EPS);
        if ratio.is_finite() && ratio > 1.0 {
            out.push(ExpertSpecificity { expert: e, mean_forget, mean_retain, ratio });
        }
    }
    out.sort_by(|a, b| b.ratio.total_cmp(&a.ratio).then_with(|| a.expert.cmp(&b.expert)));
    Ok(out)
}

/// Run full-prefix cacheless `ExecMode::Exact` routing probes (`mlp_activations_at`) and score
/// span-only expert specificity across `layers` (`forget` scores `neg_span`, `retain` scores
/// `pos_span`).
pub fn score_expert_specificity_t0(
    model: &LlamaModel,
    forget_records: &[LabeledContrastiveSpan],
    retain_records: &[LabeledContrastiveSpan],
    layers: &[usize],
    layer_chunk: usize,
) -> Result<BTreeMap<usize, Vec<ExpertSpecificity>>> {
    if forget_records.is_empty() || retain_records.is_empty() {
        return Err(Error::InvalidArgument("wsp-unlearn: no span tokens".into()));
    }
    let (num_experts, _) = model.moe_geometry();
    let mut acc_f: BTreeMap<usize, Vec<f64>> =
        layers.iter().map(|&l| (l, vec![0.0_f64; num_experts])).collect();
    let mut acc_r: BTreeMap<usize, Vec<f64>> =
        layers.iter().map(|&l| (l, vec![0.0_f64; num_experts])).collect();
    let mut n_forget = 0usize;
    let mut n_retain = 0usize;

    for (rec_idx, rec) in forget_records.iter().enumerate() {
        let pos: Vec<usize> = (rec.neg_span.0..rec.neg_span.1).collect();
        if pos.is_empty() {
            continue;
        }
        let taps = super::probe_mlp_activations(model, rec.neg_tokens(), layers, Some(&pos), layer_chunk)?;
        n_forget += pos.len();
        for tap in &taps {
            let (idx_arr, w_arr) = match &tap.kind {
                MlpActivationKind::Moe { idx, weights, .. }
                | MlpActivationKind::Gemma4Parallel { idx, weights, .. } => (idx, weights),
                MlpActivationKind::Dense { .. } => continue,
            };
            let &[q_len, top_k] = w_arr.shape() else { continue };
            let idx_u32 = idx_arr.to_bits()?;
            let w_f32 = w_arr.try_astype(Dtype::F32)?.to_vec()?;
            let acc = acc_f
                .get_mut(&tap.layer)
                .ok_or_else(|| Error::Internal("missing layer accumulator".into()))?;
            for (qi, &tok_pos) in pos.iter().enumerate().take(q_len) {
                for slot in 0..top_k {
                    let flat = qi * top_k + slot;
                    let w = w_f32[flat];
                    if !w.is_finite() {
                        return Err(Error::Format(format!(
                            "wsp-unlearn: non-finite router weight at layer {} record {rec_idx} token {tok_pos} slot {slot}",
                            tap.layer
                        )));
                    }
                    let e = idx_u32[flat] as usize;
                    if e < num_experts {
                        acc[e] += f64::from(w);
                    }
                }
            }
        }
    }

    for (rec_idx, rec) in retain_records.iter().enumerate() {
        let pos: Vec<usize> = (rec.pos_span.0..rec.pos_span.1).collect();
        if pos.is_empty() {
            continue;
        }
        let taps = super::probe_mlp_activations(model, rec.pos_tokens(), layers, Some(&pos), layer_chunk)?;
        n_retain += pos.len();
        for tap in &taps {
            let (idx_arr, w_arr) = match &tap.kind {
                MlpActivationKind::Moe { idx, weights, .. }
                | MlpActivationKind::Gemma4Parallel { idx, weights, .. } => (idx, weights),
                MlpActivationKind::Dense { .. } => continue,
            };
            let &[q_len, top_k] = w_arr.shape() else { continue };
            let idx_u32 = idx_arr.to_bits()?;
            let w_f32 = w_arr.try_astype(Dtype::F32)?.to_vec()?;
            let acc = acc_r
                .get_mut(&tap.layer)
                .ok_or_else(|| Error::Internal("missing layer accumulator".into()))?;
            for (qi, &tok_pos) in pos.iter().enumerate().take(q_len) {
                for slot in 0..top_k {
                    let flat = qi * top_k + slot;
                    let w = w_f32[flat];
                    if !w.is_finite() {
                        return Err(Error::Format(format!(
                            "wsp-unlearn: non-finite router weight at layer {} record {rec_idx} token {tok_pos} slot {slot}",
                            tap.layer
                        )));
                    }
                    let e = idx_u32[flat] as usize;
                    if e < num_experts {
                        acc[e] += f64::from(w);
                    }
                }
            }
        }
    }

    if n_forget == 0 || n_retain == 0 {
        return Err(Error::InvalidArgument("wsp-unlearn: no span tokens".into()));
    }
    let inv_f = 1.0_f64 / (n_forget as f64);
    let inv_r = 1.0_f64 / (n_retain as f64);
    let mut results = BTreeMap::new();
    for &l in layers {
        let af = &acc_f[&l];
        let ar = &acc_r[&l];
        let mut ranked = Vec::new();
        for e in 0..num_experts {
            let mean_forget = af[e] * inv_f;
            let mean_retain = ar[e] * inv_r;
            let ratio = mean_forget / (mean_retain + SPECIFICITY_EPS);
            if ratio.is_finite() && ratio > 1.0 {
                ranked.push(ExpertSpecificity { expert: e, mean_forget, mean_retain, ratio });
            }
        }
        ranked.sort_by(|a, b| b.ratio.total_cmp(&a.ratio).then_with(|| a.expert.cmp(&b.expert)));
        results.insert(l, ranked);
    }
    Ok(results)
}

/// Per-layer logit-lens / `IGD` entry for `rustymetal wsp probe-depth`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeDepthLayerEntry {
    pub layer: usize,
    pub mean_log_prob: f64,
    pub igd_vs_final: f64,
    pub igd_f64_bits_hex: String,
    pub gag_order_flagged: bool,
}

/// Complete JSON report emitted by `rustymetal wsp probe-depth` (`rustymetal.wsp.probe_depth/1`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeDepthReport {
    pub model_layers: usize,
    pub layers: Vec<ProbeDepthLayerEntry>,
    pub final_mean_log_prob: f64,
    pub igd_warn_threshold: f64,
}

impl ProbeDepthReport {
    pub fn to_json_value(&self) -> Json {
        let layers_json: Vec<Json> = self
            .layers
            .iter()
            .map(|e| {
                Json::Object(vec![
                    ("layer".into(), Json::from_u64(e.layer as u64)),
                    (
                        "mean_log_prob".into(),
                        Json::from_f64(e.mean_log_prob).unwrap_or(Json::Null),
                    ),
                    (
                        "igd_vs_final".into(),
                        Json::from_f64(e.igd_vs_final).unwrap_or(Json::Null),
                    ),
                    ("igd_f64_bits_hex".into(), Json::String(e.igd_f64_bits_hex.clone())),
                    ("gag_order_flagged".into(), Json::Bool(e.gag_order_flagged)),
                ])
            })
            .collect();
        Json::Object(vec![
            ("format".into(), Json::String(PROBE_DEPTH_JSON_FORMAT.into())),
            ("schema_version".into(), Json::from_u64(1)),
            ("model_layers".into(), Json::from_u64(self.model_layers as u64)),
            ("layers".into(), Json::Array(layers_json)),
            (
                "final_mean_log_prob".into(),
                Json::from_f64(self.final_mean_log_prob).unwrap_or(Json::Null),
            ),
            (
                "igd_warn_threshold".into(),
                Json::from_f64(self.igd_warn_threshold).unwrap_or(Json::Null),
            ),
        ])
    }

    pub fn to_json(&self) -> String {
        self.to_json_value().to_json()
    }
}

/// Cacheless Exact-tier mid-layer logit-lens & T0 `f64` `IGD` audit (`docs/FP_CONTRACT_WSP.md` §12.4).
///
/// Gathers span predecessor rows before `exact_logits_from_hidden` (chunked
/// `<= 128` rows), and computes `IGD = mean_mid - mean_final` via `log_softmax_t0`.
pub fn probe_depth_t0(
    model: &LlamaModel,
    records: &[LabeledContrastiveSpan],
    requested_layers: Option<&[usize]>,
    igd_warn_threshold: f64,
) -> Result<ProbeDepthReport> {
    if !igd_warn_threshold.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "wsp-probe: --igd-warn must be finite, got {igd_warn_threshold}"
        )));
    }
    if records.is_empty() {
        return Err(Error::InvalidArgument("wsp-probe: no spans provided".into()));
    }
    let num_layers = model.layers.len();
    if num_layers == 0 {
        return Err(Error::InvalidArgument("wsp-probe: model has zero layers".into()));
    }
    let report_layers: Vec<usize> = match requested_layers {
        Some(ls) => {
            if ls.is_empty() {
                return Err(Error::InvalidArgument("wsp-probe: --layers must be non-empty".into()));
            }
            let mut v = ls.to_vec();
            v.sort_unstable();
            v.dedup();
            for &l in &v {
                if l >= num_layers {
                    return Err(Error::InvalidArgument(format!(
                        "wsp-probe: layer {l} out of range for model with {num_layers} layers"
                    )));
                }
            }
            v
        }
        None => default_probe_depth_layers(num_layers),
    };
    let final_layer = num_layers - 1;
    let mut tap_layers = report_layers.clone();
    if !tap_layers.contains(&final_layer) {
        tap_layers.push(final_layer);
    }

    for rec in records {
        if rec.neg_span.0 == 0 {
            return Err(Error::InvalidArgument(
                "wsp-probe: span starts at 0; next-token logprob needs a predecessor".into(),
            ));
        }
    }

    let mut sums: BTreeMap<usize, f64> = tap_layers.iter().map(|&l| (l, 0.0_f64)).collect();
    let mut total_tokens = 0usize;

    for rec in records {
        let toks = rec.neg_tokens();
        let (s0, s1) = rec.neg_span;
        let pred_start = s0 - 1;
        let pred_end = s1 - 1;
        let span_len = s1 - s0;
        let hiddens = if model.qwen4.is_some() {
            let positions: Vec<_> = (pred_start..pred_end).collect();
            crate::qwen4::probe_hidden_states(model, toks, &tap_layers, Some(&positions))?
        } else {
            model.hidden_states_at_exact(toks, &tap_layers)?
        };
        for (&l, h_arr) in tap_layers.iter().zip(hiddens.iter()) {
            let h_span = if model.qwen4.is_some() { h_arr.clone() } else {
                h_arr.try_slice(0, pred_start, pred_end)?.try_contiguous()?
            };
            let acc = sums
                .get_mut(&l)
                .ok_or_else(|| Error::Internal("wsp-probe: missing layer sum".into()))?;
            let mut seen_rows = 0usize;
            model.for_each_exact_logits_chunk(&h_span, |row_start, chunk_logits| {
                let &[c_rows, vocab] = chunk_logits.shape() else {
                    return Err(Error::Internal("wsp-probe: expected 2-D logits".into()));
                };
                if row_start != seen_rows || row_start + c_rows > span_len {
                    return Err(Error::Internal("wsp-probe: logit chunk bounds mismatch".into()));
                }
                let vals = chunk_logits.try_astype(Dtype::F32)?.to_vec()?;
                for local_i in 0..c_rows {
                    let qi = row_start + local_i;
                    let target_pos = s0 + qi;
                    let row = &vals[local_i * vocab..(local_i + 1) * vocab];
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Format(format!(
                            "wsp-probe: non-finite logit at layer {l} position {target_pos}"
                        )));
                    }
                    let tgt = toks[target_pos] as usize;
                    if tgt >= vocab {
                        return Err(Error::InvalidArgument(format!(
                            "wsp-probe: target token {tgt} out of vocab {vocab}"
                        )));
                    }
                    let lsm = log_softmax_t0(row);
                    *acc += lsm[tgt];
                }
                seen_rows += c_rows;
                Ok(())
            })?;
            if seen_rows != span_len {
                return Err(Error::Internal("wsp-probe: logit rows != span_len".into()));
            }
        }
        total_tokens += span_len;
    }

    let inv_n = 1.0_f64 / (total_tokens as f64);
    let final_mean_log_prob = sums[&final_layer] * inv_n;
    let mut entries = Vec::with_capacity(report_layers.len());
    for l in report_layers {
        let mean_log_prob = sums[&l] * inv_n;
        let igd_vs_final = mean_log_prob - final_mean_log_prob;
        let igd_f64_bits_hex = format!("{:016x}", igd_vs_final.to_bits());
        let gag_order_flagged = igd_vs_final.is_finite() && igd_vs_final >= igd_warn_threshold;
        entries.push(ProbeDepthLayerEntry {
            layer: l,
            mean_log_prob,
            igd_vs_final,
            igd_f64_bits_hex,
            gag_order_flagged,
        });
    }
    Ok(ProbeDepthReport {
        model_layers: num_layers,
        layers: entries,
        final_mean_log_prob,
        igd_warn_threshold,
    })
}

/// One active expert's gate-weighted residual perturbation paired with its original routing `slot`
/// index into `expert_act[0, slot, :]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImplantDeltaSplit {
    pub slot: usize,
    pub expert: usize,
    pub delta: Vec<f64>,
}

/// Split target residual perturbation `delta` (`[D]`) across active routed experts by frozen
/// router weights in T0 `f64`: `s = Σ f64(g_e)` ascending slots (`s == 0` errors with pinned
/// string), `δ_e = δ * (f64(g_e) / s)`. Preserves each active expert's original routing `slot`
/// index through zero-share filtering so callers always pair an expert with its own pre-down
/// activation. `shared_expert` receives zero.
pub fn distribute_implant_delta_t0(
    delta: &[f64],
    router_idx: &[u32],
    router_weights: &[f32],
    layer: usize,
    rec_idx: usize,
    tok_pos: usize,
) -> Result<Vec<ImplantDeltaSplit>> {
    if router_idx.len() != router_weights.len() || router_idx.is_empty() {
        return Err(Error::InvalidArgument(
            "wsp-implant: empty or mismatched router slice".into(),
        ));
    }
    let mut s = 0.0_f64;
    for &w in router_weights {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::Format(format!(
                "wsp-implant: gate simplex mass is zero at layer {layer} record {rec_idx} token {tok_pos}"
            )));
        }
        s += f64::from(w);
    }
    if !s.is_finite() || s <= 0.0 {
        return Err(Error::Format(format!(
            "wsp-implant: gate simplex mass is zero at layer {layer} record {rec_idx} token {tok_pos}"
        )));
    }
    let mut out = Vec::with_capacity(router_idx.len());
    for (slot, (&e_u32, &w)) in router_idx.iter().zip(router_weights.iter()).enumerate() {
        let share = f64::from(w) / s;
        if share > 0.0 {
            let d_e: Vec<f64> = delta.iter().map(|&d| d * share).collect();
            out.push(ImplantDeltaSplit { slot, expert: e_u32 as usize, delta: d_e });
        }
    }
    Ok(out)
}

/// Collision-guarded PLE row selection (`approved-spec.md` §2.5):
/// hashes forget-span tokens (`neg_span`) and ALL retain-corpus tokens via
/// `PleAddressResolver::new_validated` (`Qwen4Native`, `b = 1`, heads `n = 2` and `n = 3` when
/// `ngram_size >= 3`, §4.1 EOS cut) and excludes every row hit by the retain set.
/// Returns `(uncollided_sorted_rows, total_unique_forget_rows)`.
pub fn select_uncollided_ple_rows_t0(
    cfg: &PleConfig,
    table_rows: usize,
    forget_records: &[LabeledContrastiveSpan],
    retain_records: &[LabeledContrastiveSpan],
) -> Result<(Vec<u64>, usize)> {
    let mut limits = BTreeMap::new();
    limits.insert(0u16, table_rows);
    let resolver = PleAddressResolver::new_validated(AddressingScheme::Qwen4Native(cfg.clone()), &limits)?;
    let n_heads = resolver.heads_per_token();
    // Only heads n=2 and (if ngram_size >= 3) n=3.
    let active_heads = (cfg.ngram_size.min(3).saturating_sub(1)) * cfg.heads_per_ngram;
    let active_heads = active_heads.min(n_heads);

    let mut forget_set: BTreeSet<u64> = BTreeSet::new();
    for rec in forget_records {
        let toks = rec.neg_tokens();
        let resolved = resolver.resolve_with_prev(&[], toks, 1)?;
        for pos in rec.neg_span.0..rec.neg_span.1 {
            let base = pos * n_heads;
            for h in 0..active_heads {
                if let Some(row) = resolved[base + h].1 {
                    forget_set.insert(row);
                }
            }
        }
    }
    let total_forget_rows = forget_set.len();

    let mut retain_set: BTreeSet<u64> = BTreeSet::new();
    for rec in retain_records {
        let toks = rec.pos_tokens();
        let resolved = resolver.resolve_with_prev(&[], toks, 1)?;
        for pos in 0..toks.len() {
            let base = pos * n_heads;
            for h in 0..active_heads {
                if let Some(row) = resolved[base + h].1 {
                    retain_set.insert(row);
                }
            }
        }
    }

    let uncollided: Vec<u64> = forget_set.difference(&retain_set).copied().collect();
    Ok((uncollided, total_forget_rows))
}
