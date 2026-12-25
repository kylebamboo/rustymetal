//! `rustymetal wsp unlearn` CLI subcommand: span-only routing specificity, associative depth
//! window Regime-1 retain null-space erasure, optional collision-guarded Copy-on-Read PLE scrub,
//! and optional `--audit-layers` `IGD` audit (`docs/FP_CONTRACT_WSP.md` §12.4).

use super::build_cov::parse_layers_spec;
use super::common::{
    Budget, bounded_positions, eval_kl_and_nlls, extract_router_sparse, load_wsp_model,
    mean_vec_f64,
};
use super::edit_nullspace::build_regime1_low_rank_op;
use super::{HELP, TargetKind, die_usage, load_spans_or_die, next_val};
use rustymetal::json::{self, Json};
use rustymetal::nn::FeedForward;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::miner::LabeledContrastiveSpan;
use rustymetal::wsp::{
    COV_MICROBATCH_TOKENS, ColumnTarget, CovCacheReader, DEFAULT_IGD_WARN_THRESHOLD,
    DEFAULT_MAX_NLL_DRIFT, DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA, DEFAULT_RIDGE_LAMBDA, EditOp,
    ExpertTarget, MISSING_W0_IDENTITY_ERR, NullSpaceHyperparams, RouterDriftConfig, TensorTarget,
    WeightEditSession, base_nll_drift_from_slices_t0, check_kl_guard_t0, check_write_destination,
    cov_corpus_sha256, default_unlearn_layer_range, locate_down_proj_columns,
    locate_moe_expert_columns, moe_router_drift_t0, parse_unlearn_layer_range, probe_depth_t0,
    resolve_ple_table, score_expert_specificity_t0, select_uncollided_ple_rows_t0,
    write_atomic_file,
};
use rustymetal::{Dtype, Error, Result};
use std::path::PathBuf;

pub struct UnlearnArgs {
    pub model: PathBuf,
    pub forget_spans: PathBuf,
    pub forget_records: Vec<LabeledContrastiveSpan>,
    pub retain_spans: PathBuf,
    pub retain_records: Vec<LabeledContrastiveSpan>,
    pub load_cov: PathBuf,
    pub cov_corpus_sha256: Option<String>,
    pub retain_corpus: Option<PathBuf>,
    pub cov_ctx: usize,
    pub cov_max_tokens: Option<usize>,
    pub session_state: Option<PathBuf>,
    pub layer_range: Option<String>,
    pub top_experts: usize,
    pub top_cols: usize,
    pub audit_layers: Option<Option<Vec<usize>>>,
    pub ple_damp: Option<f32>,
    pub routed_experts_only: bool,
    pub target: TargetKind,
    pub hp: NullSpaceHyperparams,
    pub max_kl: f64,
    pub budget: usize,
    pub out_dir: PathBuf,
    pub dense_nullspace: bool,
    pub device: Device,
}

use rustymetal::Device;

pub fn parse(args: &[String]) -> UnlearnArgs {
    let mut model: Option<PathBuf> = None;
    let mut forget_spans: Option<PathBuf> = None;
    let mut retain_spans: Option<PathBuf> = None;
    let mut load_cov: Option<PathBuf> = None;
    let mut cov_corpus_sha256: Option<String> = None;
    let mut retain_corpus: Option<PathBuf> = None;
    let mut cov_ctx: usize = COV_MICROBATCH_TOKENS;
    let mut cov_max_tokens: Option<usize> = None;
    let mut session_state: Option<PathBuf> = None;
    let mut layer_range: Option<String> = None;
    let mut top_experts: usize = 8;
    let mut top_cols: usize = 64;
    let mut audit_layers: Option<Option<Vec<usize>>> = None;
    let mut ple_damp: Option<f32> = None;
    let mut routed_experts_only = false;
    let mut seen_target = false;
    let mut target = TargetKind::Auto;
    let mut hp = NullSpaceHyperparams {
        lambda_null: DEFAULT_NULL_LAMBDA,
        lambda2: DEFAULT_RIDGE_LAMBDA,
        lambda_prev: DEFAULT_PREV_LAMBDA,
    };
    let mut max_kl: f64 = 0.08;
    let mut budget: usize = 25;
    let mut out_dir = PathBuf::from(".");
    let mut dense_nullspace = false;
    let mut device = Device::Gpu;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        match arg {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--model requires a value"));
                i += 1;
                model = Some(PathBuf::from(v));
            }
            "--cov-corpus-sha256" => {
                let v = args
                    .get(i)
                    .unwrap_or_else(|| die_usage("--cov-corpus-sha256 requires a value"));
                i += 1;
                if v.len() != 64 || !v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                    die_usage("--cov-corpus-sha256 must be a 64-char lowercase hex SHA-256");
                }
                cov_corpus_sha256 = Some(v.clone());
            }
            "--retain-corpus" => {
                let v = args
                    .get(i)
                    .unwrap_or_else(|| die_usage("--retain-corpus requires a value"));
                i += 1;
                retain_corpus = Some(PathBuf::from(v));
            }
            "--cov-ctx" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--cov-ctx requires a value"));
                i += 1;
                cov_ctx = v.parse().unwrap_or_else(|_| die_usage("--cov-ctx must be >= 1"));
                if cov_ctx == 0 {
                    die_usage("--cov-ctx must be >= 1");
                }
            }
            "--cov-max-tokens" => {
                let v = args
                    .get(i)
                    .unwrap_or_else(|| die_usage("--cov-max-tokens requires a value"));
                i += 1;
                let n: usize =
                    v.parse().unwrap_or_else(|_| die_usage("--cov-max-tokens must be >= 1"));
                if n == 0 {
                    die_usage("--cov-max-tokens must be >= 1");
                }
                cov_max_tokens = Some(n);
            }
            "--forget-spans" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--forget-spans requires a value"));
                i += 1;
                forget_spans = Some(PathBuf::from(v));
            }
            "--retain-spans" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--retain-spans requires a value"));
                i += 1;
                retain_spans = Some(PathBuf::from(v));
            }
            "--load-cov" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--load-cov requires a value"));
                i += 1;
                load_cov = Some(PathBuf::from(v));
            }
            "--session-state" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--session-state requires a value"));
                i += 1;
                session_state = Some(PathBuf::from(v));
            }
            "--span-only" | "--span-only=true" => {}
            "--no-span-only" | "--span-only=false" => die_usage("wsp-unlearn: --span-only is required"),
            "--layer-range" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--layer-range requires a value"));
                i += 1;
                layer_range = Some(v.clone());
            }
            "--top-experts" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--top-experts requires a value"));
                i += 1;
                top_experts = v.parse().unwrap_or_else(|_| die_usage("--top-experts must be >= 1"));
                if top_experts == 0 {
                    die_usage("--top-experts must be >= 1");
                }
            }
            "--top-cols" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--top-cols requires a value"));
                i += 1;
                top_cols = v.parse().unwrap_or_else(|_| die_usage("--top-cols must be >= 1"));
                if top_cols == 0 {
                    die_usage("--top-cols must be >= 1");
                }
            }
            "--audit-layers" => {
                if let Some(next) = args.get(i)
                    && !next.starts_with("--")
                {
                    i += 1;
                    match parse_layers_spec(next, "--audit-layers") {
                        Ok(ls) => audit_layers = Some(Some(ls)),
                        Err(e) => die_usage(&e.to_string()),
                    }
                } else {
                    audit_layers = Some(None);
                }
            }
            "--ple-damp" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--ple-damp requires a value"));
                i += 1;
                let f: f32 = v.parse().unwrap_or_else(|_| {
                    die_usage(&format!("wsp-ple: --ple-damp must be finite and in [0, 1], got {v}"))
                });
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    die_usage(&format!(
                        "wsp-ple: --ple-damp must be finite and in [0, 1], got {f}"
                    ));
                }
                ple_damp = Some(f);
            }
            "--targets" | "--target" => {
                if seen_target { die_usage("wsp: specify --targets only once"); }
                seen_target = true;
                let v = args.get(i).unwrap_or_else(|| die_usage(&format!("{arg} requires a value")));
                i += 1;
                match v.as_str() {
                    "routed-experts" => {
                        routed_experts_only = true;
                        target = TargetKind::Moe;
                    }
                    "moe" => target = TargetKind::Moe,
                    "dense" => target = TargetKind::Dense,
                    "auto" => target = TargetKind::Auto,
                    other => die_usage(&format!(
                        "{arg} must be routed-experts|moe|dense|auto, got {other:?}"
                    )),
                }
            }
            "--null-lambda" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--null-lambda requires a value"));
                i += 1;
                hp.lambda_null = v.parse().unwrap_or(f64::NAN);
            }
            "--ridge-lambda" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--ridge-lambda requires a value"));
                i += 1;
                hp.lambda2 = v.parse().unwrap_or(f64::NAN);
            }
            "--prev-lambda" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--prev-lambda requires a value"));
                i += 1;
                hp.lambda_prev = v.parse().unwrap_or(f64::NAN);
            }
            "--max-kl" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--max-kl requires a value"));
                i += 1;
                max_kl = v.parse().unwrap_or(f64::NAN);
                if !max_kl.is_finite() || max_kl < 0.0 {
                    die_usage(&format!("--max-kl must be finite >= 0, got {v:?}"));
                }
            }
            "--budget" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--budget requires a value"));
                i += 1;
                budget = v.parse().unwrap_or_else(|_| die_usage("--budget must be >= 1"));
                if budget == 0 {
                    die_usage("--budget must be >= 1");
                }
            }
            "--out" => {
                let v = args.get(i).unwrap_or_else(|| die_usage("--out requires a value"));
                i += 1;
                out_dir = PathBuf::from(v);
            }
            "--dense-nullspace" => dense_nullspace = true,
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }
    let _ = next_val;
    if let Err(e) = hp.validate() {
        die_usage(&e.to_string());
    }
    let (Some(model), Some(forget_spans), Some(retain_spans), Some(load_cov)) =
        (model, forget_spans, retain_spans, load_cov)
    else {
        die_usage("unlearn requires --model, --forget-spans, --retain-spans, and --load-cov");
    };
    if cov_corpus_sha256.is_none() && retain_corpus.is_none() {
        die_usage(
            "wsp-unlearn: retain-corpus provenance is required; pass --cov-corpus-sha256 <64-hex> or --retain-corpus <txt>",
        );
    }
    let forget_records = load_spans_or_die("--forget-spans", &forget_spans);
    let retain_records = load_spans_or_die("--retain-spans", &retain_spans);
    let out_edits = out_dir.join("edits.json");
    let mut report_inputs = vec![forget_spans.as_path(), retain_spans.as_path(), load_cov.as_path()];
    if let Some(rc) = retain_corpus.as_deref() {
        report_inputs.push(rc);
    }
    if let Some(sp) = session_state.as_deref() {
        report_inputs.push(sp);
    }
    if let Err(e) = check_write_destination(&out_edits, &report_inputs) {
        die_usage(&e.to_string());
    }
    if let Some(sp) = session_state.as_deref() {
        let mut state_guards = vec![
            forget_spans.as_path(),
            retain_spans.as_path(),
            load_cov.as_path(),
            out_edits.as_path(),
        ];
        if let Some(rc) = retain_corpus.as_deref() {
            state_guards.push(rc);
        }
        if let Err(e) = check_write_destination(sp, &state_guards) {
            die_usage(&e.to_string());
        }
    }
    UnlearnArgs {
        model,
        forget_spans,
        forget_records,
        retain_spans,
        retain_records,
        load_cov,
        cov_corpus_sha256,
        retain_corpus,
        cov_ctx,
        cov_max_tokens,
        session_state,
        layer_range,
        top_experts,
        top_cols,
        audit_layers,
        ple_damp,
        routed_experts_only,
        target,
        hp,
        max_kl,
        budget,
        out_dir,
        dense_nullspace,
        device,
    }
}

pub fn run(args: &UnlearnArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    let (mut model, tok_opt) = load_wsp_model(&args.model, args.device, args.retain_corpus.is_some(), offload)?;
    let num_layers = model.layers.len();
    let (l_start, l_end) = match &args.layer_range {
        Some(spec) => parse_unlearn_layer_range(spec, num_layers)?,
        None => default_unlearn_layer_range(num_layers),
    };
    let layers: Vec<usize> = (l_start..l_end).collect();
    if layers.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "wsp-unlearn: --layer-range {l_start}..{l_end} is outside 0..{num_layers}"
        )));
    }

    let cov = CovCacheReader::open(&args.load_cov)?;
    let w0_sha = model
        .w0_identity()
        .ok_or_else(|| Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?
        .w0_sha256
        .clone();
    cov.verify_w0_sha256(&w0_sha)?;
    if args.cov_corpus_sha256.is_none() && args.retain_corpus.is_none() {
        return Err(Error::InvalidArgument(
            "wsp-unlearn: retain-corpus provenance is required; pass --cov-corpus-sha256 <64-hex> or --retain-corpus <txt>"
                .into(),
        ));
    }
    if let Some(expected_corpus) = args.cov_corpus_sha256.as_deref() {
        cov.verify_corpus_sha256(expected_corpus)?;
    }
    if let Some(corpus_path) = args.retain_corpus.as_deref() {
        let tok = tok_opt
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("tokenizer unavailable".into()))?;
        let corpus_text = std::fs::read_to_string(corpus_path)
            .map_err(|e| Error::Io(format!("{}: {e}", corpus_path.display())))?;
        let tokens = tok.encode(&corpus_text, false)?;
        if tokens.is_empty() {
            return Err(Error::InvalidArgument(
                "wsp-unlearn: --retain-corpus produced 0 tokens".into(),
            ));
        }
        let eff_tokens: &[u32] = match args.cov_max_tokens {
            Some(m) if m > 0 => &tokens[..tokens.len().min(m)],
            _ => &tokens,
        };
        let derived_sha = cov_corpus_sha256(eff_tokens, args.cov_ctx, args.cov_max_tokens);
        cov.verify_corpus_sha256(&derived_sha)?;
    }

    let out_path = args.out_dir.join("edits.json");
    let mut report_inputs = vec![
        args.forget_spans.as_path(),
        args.retain_spans.as_path(),
        args.load_cov.as_path(),
    ];
    if let Some(rc) = args.retain_corpus.as_deref() {
        report_inputs.push(rc);
    }
    report_inputs.push(args.model.as_path());
    report_inputs.extend(offload.ple_shards());
    let mut active_inputs = report_inputs.clone();
    active_inputs.push(out_path.as_path());
    if let Some(sp) = args.session_state.as_deref() {
        check_write_destination(sp, &active_inputs)?;
        report_inputs.push(sp);
    }
    check_write_destination(&out_path, &report_inputs)?;
    let has_moe = layers.iter().any(|&l| matches!(model.layers[l].mlp, FeedForward::Moe(_)));
    let eff_target = match args.target {
        TargetKind::Auto => if has_moe { TargetKind::Moe } else { TargetKind::Dense },
        other => other,
    };
    let allow_routed = args.routed_experts_only || eff_target == TargetKind::Moe;
    let _ = rustymetal::wsp::detach_mapped_float_wsp_targets_for(&mut model, Some(&layers), false, true)?;
    let mut session = if let Some(sp) = args.session_state.as_deref()
        && sp.exists()
    {
        if args.routed_experts_only {
            WeightEditSession::load_routed_experts_only_state(&mut model, sp)?
        } else {
            WeightEditSession::load_state_with_routed_experts(&mut model, sp, allow_routed)?
        }
    } else {
        WeightEditSession::new(&model)?
    };
    if allow_routed {
        session.set_allow_routed_experts(true);
    }
    if args.routed_experts_only {
        session.set_routed_experts_only(true);
    }

    let mut budget = Budget::new(args.budget);
    let ref_rec = &args.retain_records[0];
    let kl_anchor = ref_rec.kl_anchor();
    let (base_logits, base_seq_nlls) = eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
    let _ = budget.take(1);

    let specificity_map = if eff_target == TargetKind::Moe {
        score_expert_specificity_t0(&model, &args.forget_records, &args.retain_records, &layers, 1)?
    } else {
        std::collections::BTreeMap::new()
    };

    let d_model = model.config.hidden_size;
    let f_rec = &args.forget_records[0];
    let r_rec = &args.retain_records[0];
    let f_pos = bounded_positions(f_rec.neg_span.0, f_rec.neg_span.1);
    let r_pos = bounded_positions(r_rec.pos_span.0, r_rec.pos_span.1);
    let mut accepted_any = false;
    let mut last_kl = 0.0_f64;

    for &layer in &layers {
        if !budget.take(if model.qwen4.is_some() { 6 } else { 4 }) {
            break;
        }
        let h_f = rustymetal::wsp::probe_hidden_states(&model, f_rec.neg_tokens(), &[layer])?[0]
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let h_r = rustymetal::wsp::probe_hidden_states(&model, r_rec.pos_tokens(), &[layer])?[0]
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let mut d_raw = vec![0.0_f64; d_model];
        for &p in &f_pos {
            for c in 0..d_model {
                d_raw[c] += f64::from(h_f[p * d_model + c]) / (f_pos.len() as f64);
            }
        }
        for &p in &r_pos {
            for c in 0..d_model {
                d_raw[c] -= f64::from(h_r[p * d_model + c]) / (r_pos.len() as f64);
            }
        }
        if rustymetal::wsp::normalize_f64(&d_raw).is_err() {
            continue;
        }
        let f_taps = rustymetal::wsp::probe_mlp_activations(&model, f_rec.neg_tokens(), &[layer], Some(&f_pos), 1)?;
        let r_taps = rustymetal::wsp::probe_mlp_activations(&model, r_rec.pos_tokens(), &[layer], Some(&r_pos), 1)?;
        let pullbacks = if model.qwen4.is_some() {
            let neg = rustymetal::qwen4::probe_ffn_pullback(&model, f_rec.neg_tokens(), layer, &f_pos, &d_raw)?;
            let pos = rustymetal::qwen4::probe_ffn_pullback(&model, r_rec.pos_tokens(), layer, &r_pos, &d_raw)?;
            let neg_mean = super::common::mean_vec_f64(&neg)?;
            let pos_mean = super::common::mean_vec_f64(&pos)?;
            d_raw = neg_mean.iter().zip(pos_mean).map(|(&a, b)| (a + b) * 0.5).collect();
            Some((neg, pos))
        } else {
            None
        };
        let base_r = extract_router_sparse(&r_taps[0])?;

        let mut layer_ops: Vec<(TensorTarget, Vec<f64>, EditOp)> = Vec::new();
        if eff_target == TargetKind::Moe {
            let exp_target = if model.gemma4.is_some() {
                ExpertTarget::Gemma4MoeDown
            } else {
                ExpertTarget::MoeDown
            };
            let ranked = specificity_map.get(&layer).map_or(&[][..], Vec::as_slice);
            for sp in ranked.iter().take(args.top_experts) {
                let ttarget = TensorTarget::ExpertDown(sp.expert);
                let Ok(d_res_unit) = session.project_candidate(layer, ttarget, &d_raw) else {
                    continue;
                };
                let scored = if let Some((neg, pos)) = &pullbacks {
                    rustymetal::wsp::locate_qwen4_expert_columns(
                        &model, layer, sp.expert, (&f_taps[0], neg), (&r_taps[0], pos), args.top_cols,
                    )?
                } else {
                    locate_moe_expert_columns(
                        &model, layer, exp_target, &d_res_unit, &f_taps[0], &r_taps[0], args.top_cols,
                    )?
                };
                let cols: Vec<usize> = scored
                    .iter()
                    .filter(|c| c.expert == Some(sp.expert))
                    .map(|c| c.col)
                    .collect();
                if cols.is_empty() {
                    continue;
                }
                let op = build_regime1_low_rank_op(
                    &model,
                    &session,
                    &cov,
                    layer,
                    TargetKind::Moe,
                    Some(sp.expert),
                    &d_raw,
                    &cols,
                    1.0,
                    &args.hp,
                    args.dense_nullspace,
                )?;
                layer_ops.push((ttarget, d_res_unit, op));
            }
        } else {
            let ttarget = TensorTarget::SharedDown;
            if let Ok(d_res_unit) = session.project_candidate(layer, ttarget, &d_raw) {
                let (fm, rm) = match (&f_taps[0].kind, &r_taps[0].kind) {
                    (MlpActivationKind::Dense { act: a }, MlpActivationKind::Dense { act: b })
                    | (
                        MlpActivationKind::Gemma4Parallel { dense_act: a, .. },
                        MlpActivationKind::Gemma4Parallel { dense_act: b, .. },
                    ) => (Some(mean_vec_f64(a)?), Some(mean_vec_f64(b)?)),
                    _ => (None, None),
                };
                let scored = locate_down_proj_columns(
                    &model,
                    layer,
                    ColumnTarget::DenseMlp,
                    &d_res_unit,
                    fm.as_deref(),
                    rm.as_deref(),
                    args.top_cols,
                )?;
                let cols: Vec<usize> = scored.into_iter().map(|c| c.col).collect();
                if !cols.is_empty() {
                    let op = build_regime1_low_rank_op(
                        &model,
                        &session,
                        &cov,
                        layer,
                        TargetKind::Dense,
                        None,
                        &d_raw,
                        &cols,
                        1.0,
                        &args.hp,
                        args.dense_nullspace,
                    )?;
                    layer_ops.push((ttarget, d_res_unit, op));
                }
            }
        }

        let guard_cost = 1 + usize::from(base_r.is_some());
        for (ttarget, d_res_unit, op) in layer_ops {
            if !budget.take(guard_cost) {
                break;
            }
            session.snapshot();
            let step_res: Result<(bool, f64)> = (|| {
                session.apply(&mut model, &op)?;
                let (el, enlls) = eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
                let kl_rep = check_kl_guard_t0(&base_logits, &el, args.max_kl)?;
                let mut ok = kl_rep.passed;
                if ok && base_seq_nlls.len() >= 2 && enlls.len() == base_seq_nlls.len() {
                    let mid = base_seq_nlls.len() / 2;
                    let nd = base_nll_drift_from_slices_t0(
                        &base_seq_nlls[..mid],
                        &base_seq_nlls[mid..],
                        &enlls[..mid],
                        &enlls[mid..],
                        DEFAULT_MAX_NLL_DRIFT,
                    )?;
                    ok = nd.passed;
                }
                if ok && let Some(ref br) = base_r {
                    let nt =
                        rustymetal::wsp::probe_mlp_activations(&model, r_rec.pos_tokens(), &[layer], Some(&r_pos), 1)?;
                    if let Some(nr) = extract_router_sparse(&nt[0])? {
                        ok = moe_router_drift_t0(br, &nr)?.passes(&RouterDriftConfig::default())?;
                    }
                }
                Ok((ok, kl_rep.kl))
            })();
            match step_res {
                Ok((true, kl)) => {
                    last_kl = kl;
                    let _ = session.commit_direction(layer, ttarget, &d_res_unit);
                    let _ = session.commit();
                    accepted_any = true;
                }
                Ok((false, kl)) => {
                    last_kl = kl;
                    let _ = session.rollback(&mut model)?;
                    rustymetal::alloc::clear_cache();
                }
                Err(e) => {
                    let rb = session.rollback(&mut model);
                    rustymetal::alloc::clear_cache();
                    if let Err(rb_err) = rb {
                        return Err(Error::Internal(format!("{e}; rollback also failed: {rb_err}")));
                    }
                    return Err(e);
                }
            }
        }
    }

    // Optional collision-guarded Copy-on-Read PLE damping (`--ple-damp`).
    let mut ple_rows_damped: usize = 0;
    if let Some(damp) = args.ple_damp {
        let tbl = resolve_ple_table(&model, 0)?;
        rustymetal::ple_store::validate_ple_damp(damp, tbl.is_dense_float(), &tbl.format_ggml_name())?;
        let Some(cfg) = model.qwen4.as_ref().and_then(|q4| q4.config.ple.as_ref()) else {
            return Err(Error::Unsupported(
                "wsp-ple: --ple-damp collision-guarded N-gram damping is currently supported only on Qwen4 PLE tables".into(),
            ));
        };
        let sha = tbl.shard_header_sha256().unwrap_or_default().to_string();
        if damp < 1.0 {
            let (rows, total_f) = select_uncollided_ple_rows_t0(
                cfg,
                tbl.rows(),
                &args.forget_records,
                &args.retain_records,
            )?;
            if rows.is_empty() {
                eprintln!(
                    "warning: wsp unlearn --ple-damp skipped (all {total_f} forget PLE rows collide with retain corpus)"
                );
            } else if budget.take(1) {
                session.snapshot();
                let op = EditOp::DampPleRows {
                    table_id: 0,
                    rows: rows.clone(),
                    scale_f32_bits: damp.to_bits(),
                    ple_shard_sha256: sha,
                };
                let ple_res: Result<(bool, f64)> = (|| {
                    session.apply(&mut model, &op)?;
                    let (el, enlls) = eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
                    let kl_rep = check_kl_guard_t0(&base_logits, &el, args.max_kl)?;
                    let mut ok = kl_rep.passed;
                    if ok && base_seq_nlls.len() >= 2 && enlls.len() == base_seq_nlls.len() {
                        let mid = base_seq_nlls.len() / 2;
                        let nd = base_nll_drift_from_slices_t0(
                            &base_seq_nlls[..mid],
                            &base_seq_nlls[mid..],
                            &enlls[..mid],
                            &enlls[mid..],
                            DEFAULT_MAX_NLL_DRIFT,
                        )?;
                        ok = nd.passed;
                    }
                    Ok((ok, kl_rep.kl))
                })();
                match ple_res {
                    Ok((true, kl)) => {
                        last_kl = kl;
                        let _ = session.commit();
                        ple_rows_damped = rows.len();
                        accepted_any = true;
                    }
                    Ok((false, kl)) => {
                        last_kl = kl;
                        let _ = session.rollback(&mut model)?;
                        rustymetal::alloc::clear_cache();
                    }
                    Err(e) => {
                        let rb = session.rollback(&mut model);
                        rustymetal::alloc::clear_cache();
                        if let Err(rb_err) = rb {
                            return Err(Error::Internal(format!(
                                "{e}; rollback also failed: {rb_err}"
                            )));
                        }
                        return Err(e);
                    }
                }
            }
        }
    }

    let igd_audit_json = match &args.audit_layers {
        Some(opt_ls) => {
            let rep = probe_depth_t0(
                &model,
                &args.forget_records,
                opt_ls.as_deref(),
                DEFAULT_IGD_WARN_THRESHOLD,
            )?;
            rep.to_json_value()
        }
        None => Json::Null,
    };

    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", args.out_dir.display())))?;
    let session_doc = json::parse(&session.edits_json())?;
    let schema_ver = session_doc
        .get("schema_version")
        .and_then(Json::as_u64)
        .unwrap_or(2);
    let out_doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(schema_ver)),
        ("cov_corpus_sha256".into(), Json::String(cov.header().corpus_sha256.clone())),
        ("accepted".into(), Json::Bool(accepted_any)),
        ("last_kl".into(), Json::from_f64(last_kl).unwrap_or(Json::Null)),
        ("ple_rows_damped".into(), Json::from_u64(ple_rows_damped as u64)),
        ("igd_audit".into(), igd_audit_json),
        (
            "ops".into(),
            session_doc
                .get("ops")
                .cloned()
                .unwrap_or_else(|| Json::Array(Vec::new())),
        ),
        ("session".into(), session_doc),
    ]);
    write_atomic_file(&out_path, "edits", out_doc.to_json().as_bytes(), &report_inputs)?;
    if let Some(sp) = args.session_state.as_deref()
        && accepted_any
        && session.open_snapshots() == 0
    {
        session.save_state_with_active_inputs(&model, sp, &active_inputs)?;
    }
    println!("{}", out_path.display());
    Ok(())
}
