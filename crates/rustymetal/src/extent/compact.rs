//! `REAP`-guided REM compaction (`rustymetal extent compact`, Slice 2b):
//! - `--no-heal` (default): T2/T0 `f64` REAP scoring (`((w * |scale|) * norm)`, no FMA,
//!   `reference::ops::sqrt_f64`), deterministic `total_cmp` ranking, and `0-FP-op` raw-byte
//!   slicing for homogeneous non-`NVFP4` `(L, role)` tensors (`peak_metal_alloc_bytes == 0`).
//! - `--heal`: BF16 dequantization (`dequant_f32 -> BF16`), short anchor-distillation heal vs
//!   frozen `{e_1..e_N}`, local `imatrix`, atomic GGUF v3 seal (`GgufWriter::new`, alignment
//!   `256`, `extent.compacted_from`), and T0 Core-drift exit-30 rollback (`compact_heal.rs`).
//!
//! Enforces `#![forbid(unsafe_code)]`, strict `core_fingerprint_sha256`, `E_tot <= MAX_EXPERTS`,
//! `ΔE % n_group == 0` when `n_group > 1`, `1 <= M < E_old`, and `O_NOFOLLOW` + `ReplacingFile`.

use super::compact_heal::{collect_extent_reap_scores, heal_and_seal_compacted};
use super::compact_io::{CompactPlan, prepare_compact_plan, slice_raw_bytes_no_heal};
use super::exam::CoreDriftThresholds;
use super::loss::{DEFAULT_LAMBDA_FEAT, DEFAULT_LAMBDA_ROUTER};
use super::receipt::{CompactReceipt, EXIT_OK};
use super::seal::SealQuantPolicy;
use super::study::ensure_exact_mode;
use super::open_nofollow_regular;
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use reference::ops::sqrt_f64;
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// Schema tag for optional precomputed T0 REAP score JSON (`--scores <file.json>`).
pub const COMPACT_SCORES_SCHEMA: &str = "rustymetal.extent.reap/1";
/// Defensive hard ceiling (`1 MiB`) for `--scores <file.json>`.
pub const MAX_COMPACT_SCORES_BYTES: usize = 1_048_576;

/// REAP expert ranking criterion (`docs/FP_CONTRACT_PRUNE.md` §4).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CompactCriterion {
    /// Conditional mean contribution when routed: `wsum[e] / max(fire[e], 1)`.
    #[default]
    ReapMean,
    /// Total layer probability mass contribution: `wsum[e] / max(token_passes, 1)`.
    ReapMass,
}

impl CompactCriterion {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "reap-mean" => Ok(Self::ReapMean),
            "reap-mass" => Ok(Self::ReapMass),
            other => Err(Error::InvalidArgument(format!(
                "extent compact: unknown --criterion {other:?} (expected reap-mean or reap-mass)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReapMean => "reap-mean",
            Self::ReapMass => "reap-mass",
        }
    }
}

/// Per-layer T0 host `f64` REAP accumulators over the `E_old = Σ ΔE_j` candidate extent experts.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactLayerStats {
    pub token_passes: u64,
    pub fire: Vec<u64>,
    pub wsum: Vec<f64>,
}

impl CompactLayerStats {
    pub fn new_zeroed(e_old: usize) -> Self {
        Self { token_passes: 0, fire: vec![0; e_old], wsum: vec![0.0_f64; e_old] }
    }
}

/// Configuration for `extent compact`.
#[derive(Clone, Debug)]
pub struct ExtentCompactOptions {
    pub extent_id: String,
    pub keep_experts: usize,
    pub keep_experts_per_layer: BTreeMap<u32, usize>,
    pub heal: bool,
    pub criterion: CompactCriterion,
    pub precomputed_scores: Option<BTreeMap<u32, CompactLayerStats>>,
    pub calib_texts: Vec<String>,
    pub anchor_probes: Vec<String>,
    pub index_card: Option<String>,
    pub quant: SealQuantPolicy,
    pub use_imatrix: bool,
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub lambda_feat: f32,
    pub lambda_router: f32,
    pub drift: CoreDriftThresholds,
}

impl Default for ExtentCompactOptions {
    fn default() -> Self {
        Self {
            extent_id: "compacted".into(),
            keep_experts: 1,
            keep_experts_per_layer: BTreeMap::new(),
            heal: false,
            criterion: CompactCriterion::ReapMean,
            precomputed_scores: None,
            calib_texts: Vec::new(),
            anchor_probes: Vec::new(),
            index_card: None,
            quant: SealQuantPolicy::Auto,
            use_imatrix: true,
            epochs: 1,
            lr: 1e-4,
            weight_decay: 0.0,
            lambda_feat: DEFAULT_LAMBDA_FEAT,
            lambda_router: DEFAULT_LAMBDA_ROUTER,
            drift: CoreDriftThresholds::default(),
        }
    }
}

/// Result of [`compact_extents`] or [`compact_extents_no_heal_raw`].
#[derive(Clone, Debug)]
pub struct CompactOutcome {
    pub receipt: CompactReceipt,
    pub output_sha256: Option<String>,
    pub warnings: Vec<String>,
    pub rollback_stderr: Option<String>,
    pub kept_per_layer: BTreeMap<u32, Vec<usize>>,
    pub scores_per_layer: BTreeMap<u32, CompactLayerStats>,
}

/// Pure T0 host `f64` REAP accumulator for candidate extent experts `[E_core .. E_core + E_old)`:
/// plain IEEE-754 `f64` `+`, `*`, `/` and [`reference::ops::sqrt_f64`] only (zero FMA / libm),
/// strictly ascending `(t, m, k)`, left-associated `((w_dt * |scale_e|) * norm)`, atomic commit.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_extent_reap_step_t0(
    stats: &mut CompactLayerStats,
    layer: u32,
    e_core: usize,
    t_chunk: usize,
    top_k: usize,
    d_out: usize,
    idx: &[u32],
    w_dt: &[f32],
    y_pre_scale: &[f32],
    down_scale: Option<&[f32]>,
) -> Result<()> {
    let e_old = stats.fire.len();
    if stats.wsum.len() != e_old || e_old == 0 {
        return Err(Error::InvalidArgument(format!(
            "extent compact: invalid stats buffer at layer {layer}"
        )));
    }
    let slots = t_chunk
        .checked_mul(top_k)
        .ok_or_else(|| Error::InvalidArgument("extent compact: t_chunk * top_k overflow".into()))?;
    let y_need = slots
        .checked_mul(d_out)
        .ok_or_else(|| Error::InvalidArgument("extent compact: expert output size overflow".into()))?;
    if idx.len() != slots || w_dt.len() != slots || y_pre_scale.len() != y_need {
        return Err(Error::InvalidArgument(format!(
            "extent compact: REAP tap shape mismatch at layer {layer} (t={t_chunk}, k={top_k}, d={d_out})"
        )));
    }
    if down_scale.is_some_and(|sc| sc.len() != e_old) {
        return Err(Error::InvalidArgument(format!(
            "extent compact: down_scale length mismatch with e_old={e_old} at layer {layer}"
        )));
    }

    let mut fire_next = stats.fire.clone();
    let mut wsum_next = stats.wsum.clone();
    for t in 0..t_chunk {
        for m in 0..top_k {
            let slot = t * top_k + m;
            let global_e = idx[slot] as usize;
            if global_e < e_core {
                continue;
            }
            let e = global_e - e_core;
            if e >= e_old {
                return Err(Error::Format(format!(
                    "extent compact: routed expert {global_e} >= e_tot {} at layer {layer}",
                    e_core + e_old
                )));
            }
            let w_val = f64::from(w_dt[slot]);
            if !w_val.is_finite() {
                return Err(Error::Format(format!(
                    "extent compact: non-finite router weight ({w_val}) at layer {layer} expert {e}"
                )));
            }
            let scale_abs = f64::from(down_scale.map_or(1.0_f32, |s| s[e]).abs());
            if !scale_abs.is_finite() {
                return Err(Error::Format(format!(
                    "extent compact: non-finite expert scale ({scale_abs}) at layer {layer} expert {e}"
                )));
            }
            let row = &y_pre_scale[slot * d_out..(slot + 1) * d_out];
            let mut sum_sq = 0.0_f64;
            for &v in row {
                let vf = f64::from(v);
                if !vf.is_finite() {
                    return Err(Error::Format(format!(
                        "extent compact: non-finite expert output ({vf}) at layer {layer} expert {e}"
                    )));
                }
                let sq = vf * vf;
                sum_sq += sq;
            }
            if !sum_sq.is_finite() {
                return Err(Error::Format(format!(
                    "extent compact: non-finite norm^2 ({sum_sq}) at layer {layer} expert {e}"
                )));
            }
            let norm = sqrt_f64(sum_sq);
            let ws = w_val * scale_abs;
            let contrib = ws * norm;
            if !contrib.is_finite() {
                return Err(Error::Format(format!(
                    "extent compact: non-finite REAP contribution ({contrib}) at layer {layer} expert {e}"
                )));
            }
            let next_w = wsum_next[e] + contrib;
            if !next_w.is_finite() {
                return Err(Error::Format(format!(
                    "extent compact: non-finite wsum ({next_w}) at layer {layer} expert {e}"
                )));
            }
            fire_next[e] = fire_next[e].checked_add(1).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "extent compact: fire counter overflow at layer {layer} expert {e}"
                ))
            })?;
            wsum_next[e] = next_w;
        }
    }

    let next_passes = stats.token_passes.checked_add(t_chunk as u64).ok_or_else(|| {
        Error::InvalidArgument(format!("extent compact: token_passes overflow at layer {layer}"))
    })?;
    stats.token_passes = next_passes;
    stats.fire = fire_next;
    stats.wsum = wsum_next;
    Ok(())
}

/// Deterministic T0 `f64` ranking (`b.score.total_cmp(&a.score).then_with(|| a.expert.cmp(&b.expert))`),
/// respecting `n_group > 1` group budgets and returning strictly ascending surviving expert IDs.
pub fn select_kept_extent_experts_t0(
    layer: u32,
    stats: &CompactLayerStats,
    keep_m: usize,
    n_group: usize,
    criterion: CompactCriterion,
) -> Result<Vec<usize>> {
    let e_old = stats.fire.len();
    if stats.wsum.len() != e_old || e_old == 0 {
        return Err(Error::Format(format!(
            "extent compact: empty or mismatched REAP stats at layer {layer}"
        )));
    }
    if keep_m == 0 || keep_m >= e_old {
        return Err(Error::InvalidArgument(format!(
            "extent compact: target experts {keep_m} at layer {layer} must satisfy 1 <= M < E_old ({e_old})"
        )));
    }
    let ng = n_group.max(1);
    if ng > 1 {
        if !e_old.is_multiple_of(ng) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: added experts {e_old} not divisible by v3_routing n_group={ng} at layer {layer}"
            )));
        }
        if !keep_m.is_multiple_of(ng) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: added experts {keep_m} not divisible by v3_routing n_group={ng} at layer {layer}"
            )));
        }
    }

    let mut scores = Vec::with_capacity(e_old);
    for e in 0..e_old {
        let denom = match criterion {
            CompactCriterion::ReapMean => stats.fire[e].max(1) as f64,
            CompactCriterion::ReapMass => stats.token_passes.max(1) as f64,
        };
        let sc = stats.wsum[e] / denom;
        if !sc.is_finite() {
            return Err(Error::Format(format!(
                "extent compact: non-finite REAP score ({sc}) at layer {layer} expert {e}"
            )));
        }
        scores.push(sc);
    }

    let group_size = e_old / ng;
    let keep_per_group = keep_m / ng;
    let mut kept = Vec::with_capacity(keep_m);
    for g in 0..ng {
        let lo = g * group_size;
        let hi = lo + group_size;
        let mut cand: Vec<(usize, f64)> = (lo..hi).map(|e| (e, scores[e])).collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        kept.extend(cand.into_iter().take(keep_per_group).map(|(e, _)| e));
    }
    kept.sort_unstable();
    Ok(kept)
}

/// Serialize per-layer T0 REAP scores to compact UTF-8 JSON (`rustymetal.extent.reap/1`).
pub fn encode_compact_scores_json(layers: &BTreeMap<u32, CompactLayerStats>) -> Result<Vec<u8>> {
    let mut entries = Vec::with_capacity(layers.len());
    for (&l, st) in layers {
        if st.fire.len() != st.wsum.len() {
            return Err(Error::Format(format!("extent compact: fire/wsum length mismatch at layer {l}")));
        }
        let fire_arr = st.fire.iter().map(|&c| Json::from_u64(c)).collect();
        let mut wsum_arr = Vec::with_capacity(st.wsum.len());
        for (e, &w) in st.wsum.iter().enumerate() {
            wsum_arr.push(Json::from_f64(w).ok_or_else(|| {
                Error::Format(format!("extent compact: non-finite wsum ({w}) at layer {l} expert {e}"))
            })?);
        }
        entries.push((l.to_string(), Json::Object(vec![
            ("token_passes".into(), Json::from_u64(st.token_passes)),
            ("fire".into(), Json::Array(fire_arr)),
            ("wsum".into(), Json::Array(wsum_arr)),
        ])));
    }
    let mut s = Json::Object(vec![
        ("schema".into(), Json::String(COMPACT_SCORES_SCHEMA.into())),
        ("layers".into(), Json::Object(entries)),
    ]).to_json();
    s.push('\n');
    let bytes = s.into_bytes();
    if bytes.len() > MAX_COMPACT_SCORES_BYTES {
        return Err(Error::Format(format!("extent compact: scores JSON {} B exceeds {MAX_COMPACT_SCORES_BYTES} B limit", bytes.len())));
    }
    Ok(bytes)
}

/// Read and strictly validate `--scores <file.json>` (`O_NOFOLLOW`, `<= 1 MiB`, finite `f64`).
pub fn parse_compact_scores_json(path: &Path) -> Result<BTreeMap<u32, CompactLayerStats>> {
    let f = open_nofollow_regular(path)?;
    let meta = f.metadata().map_err(|e| Error::Io(format!("extent compact scores {}: {e}", path.display())))?;
    if meta.len() > MAX_COMPACT_SCORES_BYTES as u64 {
        return Err(Error::Format(format!("extent compact: scores file {} exceeds {MAX_COMPACT_SCORES_BYTES} B limit", path.display())));
    }
    let mut buf = Vec::new();
    f.take((MAX_COMPACT_SCORES_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| Error::Io(format!("extent compact scores {}: {e}", path.display())))?;
    if buf.len() > MAX_COMPACT_SCORES_BYTES {
        return Err(Error::Format(format!("extent compact: scores file {} exceeds {MAX_COMPACT_SCORES_BYTES} B limit", path.display())));
    }
    let root = json::parse_bytes(&buf).map_err(|e| Error::Format(format!("extent compact scores {}: {e}", path.display())))?;
    if root.get("schema").and_then(Json::as_str) != Some(COMPACT_SCORES_SCHEMA) {
        return Err(Error::Format(format!("extent compact: invalid scores schema in {} (expected {COMPACT_SCORES_SCHEMA:?})", path.display())));
    }
    let layers_obj = root.get("layers").and_then(Json::as_object)
        .ok_or_else(|| Error::Format("extent compact: scores missing \"layers\" object".into()))?;
    let mut out = BTreeMap::new();
    for (k, v) in layers_obj {
        let layer: u32 = k.parse().map_err(|_| Error::Format(format!("extent compact: invalid layer key {k:?}")))?;
        if out.contains_key(&layer) {
            return Err(Error::Format(format!(
                "extent compact: duplicate layer {layer} in scores JSON (key {k:?})"
            )));
        }
        let token_passes = v.get("token_passes").and_then(Json::as_u64)
            .ok_or_else(|| Error::Format(format!("extent compact: layer {layer} missing token_passes")))?;
        let fire_arr = v.get("fire").and_then(Json::as_array)
            .ok_or_else(|| Error::Format(format!("extent compact: layer {layer} missing fire")))?;
        let wsum_arr = v.get("wsum").and_then(Json::as_array)
            .ok_or_else(|| Error::Format(format!("extent compact: layer {layer} missing wsum")))?;
        if fire_arr.len() != wsum_arr.len() || fire_arr.is_empty() {
            return Err(Error::Format(format!("extent compact: layer {layer} fire/wsum length mismatch or empty")));
        }
        let fire: Vec<u64> = fire_arr.iter()
            .map(|x| x.as_u64().ok_or_else(|| Error::Format(format!("extent compact: bad fire at layer {layer}"))))
            .collect::<Result<_>>()?;
        let wsum: Vec<f64> = wsum_arr.iter()
            .map(|x| x.as_f64().filter(|f| f.is_finite()).ok_or_else(|| Error::Format(format!("extent compact: non-finite wsum at layer {layer}"))))
            .collect::<Result<_>>()?;
        out.insert(layer, CompactLayerStats { token_passes, fire, wsum });
    }
    Ok(out)
}

fn rank_all_layers(
    plan: &CompactPlan,
    scores: &BTreeMap<u32, CompactLayerStats>,
    criterion: CompactCriterion,
) -> Result<BTreeMap<u32, Vec<usize>>> {
    let mut kept_per_layer = BTreeMap::new();
    for lp in &plan.layers {
        let st = scores.get(&lp.layer).ok_or_else(|| {
            Error::InvalidArgument(format!("extent compact: missing REAP scores for layer {}", lp.layer))
        })?;
        if st.fire.len() != lp.e_old || st.wsum.len() != lp.e_old {
            return Err(Error::Format(format!(
                "extent compact: REAP score length {} != e_old {} at layer {}",
                st.fire.len(),
                lp.e_old,
                lp.layer
            )));
        }
        let kept = select_kept_extent_experts_t0(lp.layer, st, lp.keep_m, lp.n_group, criterion)?;
        kept_per_layer.insert(lp.layer, kept);
    }
    Ok(kept_per_layer)
}

/// Lightweight (`< 5 ms`, header-only, no Core SHA-256 or weight mapping) pre-load check
/// validating output hygiene, `.extent.gguf` headers (`NVFP4`, `GgmlType`, duplicate `extent.id`,
/// `M < E_old`, `MAX_EXPERTS`, `n_group`), `MAX_ANCHOR_PROBES_BYTES`, and `--scores` structure.
pub fn precheck_compact_headers(
    core_model_path: &Path,
    input_paths: &[PathBuf],
    output_path: &Path,
    opts: &ExtentCompactOptions,
) -> Result<()> {
    let plan = prepare_compact_plan(core_model_path, input_paths, output_path, opts, None, false)?;
    if let Some(ref scores) = opts.precomputed_scores {
        let _ = rank_all_layers(&plan, scores, opts.criterion)?;
    }
    Ok(())
}

/// Pure host `--no-heal` raw-byte compaction from precomputed T0 REAP scores:
/// **0 FP ops**, **0 Metal allocations** (`peak_metal_alloc_bytes == 0`), header-only Core check.
pub fn compact_extents_no_heal_raw(
    core_model_path: &Path,
    input_paths: &[PathBuf],
    output_path: &Path,
    opts: &ExtentCompactOptions,
) -> Result<CompactOutcome> {
    if opts.heal {
        return Err(Error::InvalidArgument(
            "extent compact: compact_extents_no_heal_raw does not support --heal".into(),
        ));
    }
    let Some(ref scores) = opts.precomputed_scores else {
        return Err(Error::InvalidArgument(
            "extent compact: compact_extents_no_heal_raw requires precomputed_scores".into(),
        ));
    };
    let plan = prepare_compact_plan(core_model_path, input_paths, output_path, opts, None, true)?;
    let kept_per_layer = rank_all_layers(&plan, scores, opts.criterion)?;
    let sha = slice_raw_bytes_no_heal(&plan, &kept_per_layer, output_path, opts)?;

    let experts_before: usize = plan.layers.iter().map(|lp| lp.e_old).sum();
    let experts_after: usize = plan.layers.iter().map(|lp| lp.keep_m).sum();
    Ok(CompactOutcome {
        receipt: CompactReceipt {
            status: "ok".into(),
            exit_code: EXIT_OK,
            extent_id: opts.extent_id.clone(),
            output: output_path.display().to_string(),
            inputs_count: plan.inputs.len(),
            experts_before,
            experts_after,
            guard_kl: None,
            guard_router_tv: None,
            rolled_back: false,
            breached_guards: Vec::new(),
        },
        output_sha256: Some(sha),
        warnings: Vec::new(),
        rollback_stderr: None,
        kept_per_layer,
        scores_per_layer: scores.clone(),
    })
}

/// Full `extent compact` entry point supporting both `--no-heal` (default) and `--heal`.
/// Runs T2 `ExecMode::Exact` REAP collection if `opts.precomputed_scores` is `None`.
pub fn compact_extents(
    model: &mut LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    input_paths: &[PathBuf],
    output_path: &Path,
    opts: &ExtentCompactOptions,
) -> Result<CompactOutcome> {
    ensure_exact_mode(model, "compact")?;
    if opts.heal {
        opts.drift.validate_for("compact")?;
        if opts.epochs == 0 {
            return Err(Error::InvalidArgument("extent compact: --epochs must be >= 1".into()));
        }
        for (name, val) in [
            ("--lr", opts.lr),
            ("--weight-decay", opts.weight_decay),
            ("--lambda-feat", opts.lambda_feat),
            ("--lambda-router", opts.lambda_router),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "extent compact: {name} must be finite >= 0"
                )));
            }
        }
    }

    let plan = prepare_compact_plan(core_model_path, input_paths, output_path, opts, Some(model), true)?;
    let anchor_probes = if opts.anchor_probes.is_empty() {
        plan.inputs[0].header.meta.anchor_probes.clone()
    } else {
        opts.anchor_probes.clone()
    };
    let scores = match opts.precomputed_scores {
        Some(ref pre) => pre.clone(),
        None => collect_extent_reap_scores(model, tokenizer, &plan, &anchor_probes, &opts.calib_texts)?,
    };
    let kept_per_layer = rank_all_layers(&plan, &scores, opts.criterion)?;

    if !opts.heal {
        let sha = slice_raw_bytes_no_heal(&plan, &kept_per_layer, output_path, opts)?;
        let experts_before: usize = plan.layers.iter().map(|lp| lp.e_old).sum();
        let experts_after: usize = plan.layers.iter().map(|lp| lp.keep_m).sum();
        return Ok(CompactOutcome {
            receipt: CompactReceipt {
                status: "ok".into(),
                exit_code: EXIT_OK,
                extent_id: opts.extent_id.clone(),
                output: output_path.display().to_string(),
                inputs_count: plan.inputs.len(),
                experts_before,
                experts_after,
                guard_kl: None,
                guard_router_tv: None,
                rolled_back: false,
                breached_guards: Vec::new(),
            },
            output_sha256: Some(sha),
            warnings: Vec::new(),
            rollback_stderr: None,
            kept_per_layer,
            scores_per_layer: scores,
        });
    }

    heal_and_seal_compacted(
        model,
        core_model_path,
        tokenizer,
        &plan,
        &kept_per_layer,
        &scores,
        &anchor_probes,
        output_path,
        opts,
    )
}
