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
    ColumnTarget, CovCacheReader, DEFAULT_IGD_WARN_THRESHOLD, DEFAULT_MAX_NLL_DRIFT,
    DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA, DEFAULT_RIDGE_LAMBDA, EditOp, ExpertTarget,
    MISSING_W0_IDENTITY_ERR, NullSpaceHyperparams, RouterDriftConfig, WeightEditSession,
    base_nll_drift_from_slices_t0, check_kl_guard_t0, check_write_destination,
    default_unlearn_layer_range, locate_down_proj_columns, locate_moe_expert_columns,
    moe_router_drift_t0, parse_unlearn_layer_range, probe_depth_t0, resolve_ple_table,
    score_expert_specificity_t0, select_uncollided_ple_rows_t0,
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
    let mut session_state: Option<PathBuf> = None;
    let mut layer_range: Option<String> = None;
    let mut top_experts: usize = 8;
    let mut top_cols: usize = 64;
    let mut audit_layers: Option<Option<Vec<usize>>> = None;
    let mut ple_damp: Option<f32> = None;
    let mut routed_experts_only = false;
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
            "--ple" | "--offload" => {
                if i >= args.len() {
                    die_usage(&format!("{arg} requires a value"));
                }
                i += 1;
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
    let forget_records = load_spans_or_die("--forget-spans", &forget_spans);
    let retain_records = load_spans_or_die("--retain-spans", &retain_spans);
    if let Some(sp) = session_state.as_deref() {
        let out_edits = out_dir.join("edits.json");
        let guards = [
            forget_spans.as_path(),
            retain_spans.as_path(),
            load_cov.as_path(),
            out_edits.as_path(),
        ];
        if let Err(e) = check_write_destination(sp, &guards) {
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

pub fn run(args: &UnlearnArgs) -> Result<()> {
    let (mut model, _) = load_wsp_model(&args.model, args.device, false)?;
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

    let out_path = args.out_dir.join("edits.json");
    let active_inputs = [
        args.forget_spans.as_path(),
        args.retain_spans.as_path(),
        args.load_cov.as_path(),
        out_path.as_path(),
    ];
    let mut session = if let Some(sp) = args.session_state.as_deref()
        && sp.exists()
    {
        WeightEditSession::load_state(&mut model, sp)?
    } else {
        WeightEditSession::new(&model)?
    };
    if args.routed_experts_only {
        session.set_routed_experts_only(true);
    }

    let mut budget = Budget::new(args.budget);
    let ref_rec = &args.retain_records[0];
    let kl_anchor = ref_rec.kl_anchor();
    let (base_logits, base_seq_nlls) = eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
    let _ = budget.take(1);

    let has_moe = layers.iter().any(|&l| matches!(model.layers[l].mlp, FeedForward::Moe(_)));
    let eff_target = match args.target {
        TargetKind::Auto => if has_moe { TargetKind::Moe } else { TargetKind::Dense },
        other => other,
    };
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
        if !budget.take(2) {
            break;
        }
        let h_f = model.hidden_states_at_exact(f_rec.neg_tokens(), &[layer])?[0]
            .try_astype(Dtype::F32)?
            .to_vec()?;
        let h_r = model.hidden_states_at_exact(r_rec.pos_tokens(), &[layer])?[0]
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
        let Ok(d_unit) = rustymetal::wsp::normalize_f64(&d_raw) else {
            continue;
        };
        let f_taps = model.mlp_activations_at(f_rec.neg_tokens(), &[layer], Some(&f_pos), 1)?;
        let r_taps = model.mlp_activations_at(r_rec.pos_tokens(), &[layer], Some(&r_pos), 1)?;
        let base_r = extract_router_sparse(&r_taps[0])?;

        let mut layer_ops: Vec<EditOp> = Vec::new();
        if eff_target == TargetKind::Moe {
            let ranked = specificity_map.get(&layer).map_or(&[][..], Vec::as_slice);
            for sp in ranked.iter().take(args.top_experts) {
                let scored = locate_moe_expert_columns(
                    &model,
                    layer,
                    ExpertTarget::MoeDown,
                    &d_unit,
                    &f_taps[0],
                    &r_taps[0],
                    args.top_cols,
                )?;
                let cols: Vec<usize> = scored
                    .iter()
                    .filter(|c| c.expert == Some(sp.expert))
                    .map(|c| c.col)
                    .collect();
                let cols = if cols.is_empty() { vec![0] } else { cols };
                if let Ok(op) = build_regime1_low_rank_op(
                    &model,
                    &session,
                    &cov,
                    layer,
                    TargetKind::Moe,
                    Some(sp.expert),
                    &d_unit,
                    &cols,
                    1.0,
                    &args.hp,
                    args.dense_nullspace,
                ) {
                    layer_ops.push(op);
                }
            }
        } else {
            let (fm, rm) = match (&f_taps[0].kind, &r_taps[0].kind) {
                (MlpActivationKind::Dense { act: a }, MlpActivationKind::Dense { act: b }) => {
                    (Some(mean_vec_f64(a)?), Some(mean_vec_f64(b)?))
                }
                _ => (None, None),
            };
            let scored = locate_down_proj_columns(
                &model,
                layer,
                ColumnTarget::DenseMlp,
                &d_unit,
                fm.as_deref(),
                rm.as_deref(),
                args.top_cols,
            )?;
            let cols: Vec<usize> = scored.into_iter().map(|c| c.col).collect();
            if !cols.is_empty()
                && let Ok(op) = build_regime1_low_rank_op(
                    &model,
                    &session,
                    &cov,
                    layer,
                    TargetKind::Dense,
                    None,
                    &d_unit,
                    &cols,
                    1.0,
                    &args.hp,
                    args.dense_nullspace,
                )
            {
                layer_ops.push(op);
            }
        }

        for op in layer_ops {
            if !budget.take(1) {
                break;
            }
            session.snapshot();
            session.apply(&mut model, &op)?;
            let (el, enlls) = eval_kl_and_nlls(&model, ref_rec.pos_tokens(), kl_anchor)?;
            let kl_rep = check_kl_guard_t0(&base_logits, &el, args.max_kl)?;
            last_kl = kl_rep.kl;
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
                let nt = model.mlp_activations_at(r_rec.pos_tokens(), &[layer], Some(&r_pos), 1)?;
                if let Some(nr) = extract_router_sparse(&nt[0])? {
                    ok = moe_router_drift_t0(br, &nr)?.passes(&RouterDriftConfig::default())?;
                }
            }
            if ok {
                let _ = session.commit();
                accepted_any = true;
            } else {
                let _ = session.rollback(&mut model)?;
                rustymetal::alloc::clear_cache();
            }
        }
    }

    // Optional collision-guarded Copy-on-Read PLE damping (`--ple-damp`).
    let mut ple_rows_damped: usize = 0;
    if let Some(damp) = args.ple_damp {
        let tbl = resolve_ple_table(&model, 0)?;
        let sha = tbl.shard_header_sha256().unwrap_or_default().to_string();
        if damp < 1.0
            && let Some(q4) = &model.qwen4
            && let Some(cfg) = &q4.config.ple
        {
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
            } else {
                session.snapshot();
                let op = EditOp::DampPleRows {
                    table_id: 0,
                    rows: rows.clone(),
                    scale_f32_bits: damp.to_bits(),
                    ple_shard_sha256: sha,
                };
                session.apply(&mut model, &op)?;
                let _ = session.commit();
                ple_rows_damped = rows.len();
                accepted_any = true;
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
    std::fs::write(&out_path, out_doc.to_json())
        .map_err(|e| Error::Io(format!("{}: {e}", out_path.display())))?;
    if let Some(sp) = args.session_state.as_deref()
        && accepted_any
        && session.open_snapshots() == 0
    {
        session.save_state_with_active_inputs(&model, sp, &active_inputs)?;
    }
    println!("{}", out_path.display());
    Ok(())
}
