//! `rustymetal wsp implant` CLI subcommand: closed-form Regime-2 Woodbury associative writes
//! (`MoEEdit` / `AnyEdit`) with gate-weighted residual splitting across routed experts, sharing
//! `--session-state` (`committed_keys` `K₁` folding) and `.cov` with `wsp unlearn`
//! (`docs/FP_CONTRACT_WSP.md` §12.4).

use super::common::{
    Budget, eval_kl_and_nlls, extract_router_sparse, load_wsp_model, SparseRouterSeq,
};
use super::edit_nullspace::select_top_key_cols;
use super::{HELP, TargetKind, die_usage, next_val};
use rustymetal::json::{self, Json};
use rustymetal::nn::FeedForward;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    ColumnTarget, CovCacheReader, DEFAULT_MAX_NLL_DRIFT, DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA,
    DEFAULT_RIDGE_LAMBDA, EditOp, ExpertTarget, KvAxiomRecord, MAX_LOW_RANK,
    MISSING_W0_IDENTITY_ERR, NullSpaceHyperparams, RouterDriftConfig, TargetKey, WeightEditSession,
    base_nll_drift_from_slices_t0, check_kl_guard_t0, check_predown_axiom_supported,
    check_write_destination, distribute_implant_delta_t0, moe_router_drift_t0,
    parse_kv_axioms_jsonl, prepare_and_factor_c0_t0, solve_regime2_woodbury_t0,
};
use rustymetal::{Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub struct ImplantArgs {
    pub model: PathBuf,
    pub axioms_path: PathBuf,
    pub axioms: Vec<KvAxiomRecord>,
    pub load_cov: PathBuf,
    pub session_state: Option<PathBuf>,
    pub routed_experts_only: bool,
    pub target: TargetKind,
    pub hp: NullSpaceHyperparams,
    pub max_kl: f64,
    pub max_nll_drift: f64,
    pub budget: usize,
    pub top_cols: usize,
    pub dense_nullspace: bool,
    pub out_dir: PathBuf,
    pub device: Device,
}

pub fn parse(args: &[String]) -> ImplantArgs {
    let mut model: Option<PathBuf> = None;
    let mut axioms_path: Option<PathBuf> = None;
    let mut load_cov: Option<PathBuf> = None;
    let mut session_state: Option<PathBuf> = None;
    let mut routed_experts_only = false;
    let mut seen_target = false;
    let mut target = TargetKind::Auto;
    let mut hp = NullSpaceHyperparams {
        lambda_null: DEFAULT_NULL_LAMBDA,
        lambda2: DEFAULT_RIDGE_LAMBDA,
        lambda_prev: DEFAULT_PREV_LAMBDA,
    };
    let mut max_kl: f64 = 0.08;
    let mut max_nll_drift: f64 = DEFAULT_MAX_NLL_DRIFT;
    let mut budget: usize = 25;
    let mut top_cols: usize = 64;
    let mut dense_nullspace = false;
    let mut out_dir = PathBuf::from(".");
    let mut device = Device::Gpu;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut it, "--model"))),
            "--axioms" => axioms_path = Some(PathBuf::from(next_val(&mut it, "--axioms"))),
            "--load-cov" => load_cov = Some(PathBuf::from(next_val(&mut it, "--load-cov"))),
            "--session-state" => {
                session_state = Some(PathBuf::from(next_val(&mut it, "--session-state")));
            }
            "--targets" | "--target" => {
                if seen_target { die_usage("wsp: specify --targets only once"); }
                seen_target = true;
                let raw = next_val(&mut it, arg);
                match raw {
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
                hp.lambda_null = next_val(&mut it, "--null-lambda").parse().unwrap_or(f64::NAN);
            }
            "--ridge-lambda" => {
                hp.lambda2 = next_val(&mut it, "--ridge-lambda").parse().unwrap_or(f64::NAN);
            }
            "--prev-lambda" => {
                hp.lambda_prev = next_val(&mut it, "--prev-lambda").parse().unwrap_or(f64::NAN);
            }
            "--max-kl" => {
                let raw = next_val(&mut it, "--max-kl");
                max_kl = raw.parse().unwrap_or(f64::NAN);
                if !max_kl.is_finite() || max_kl < 0.0 {
                    die_usage(&format!("--max-kl must be finite >= 0, got {raw:?}"));
                }
            }
            "--max-nll-drift" => {
                let raw = next_val(&mut it, "--max-nll-drift");
                max_nll_drift = raw.parse().unwrap_or(f64::NAN);
                if !max_nll_drift.is_finite() || max_nll_drift < 0.0 {
                    die_usage(&format!("--max-nll-drift must be finite >= 0, got {raw:?}"));
                }
            }
            "--budget" => {
                let raw = next_val(&mut it, "--budget");
                budget = raw.parse().unwrap_or_else(|_| die_usage("--budget must be >= 1"));
                if budget == 0 {
                    die_usage("--budget must be >= 1");
                }
            }
            "--top-cols" => {
                let raw = next_val(&mut it, "--top-cols");
                top_cols = raw.parse().unwrap_or_else(|_| die_usage("--top-cols must be >= 1"));
                if top_cols == 0 {
                    die_usage("--top-cols must be >= 1");
                }
            }
            "--dense-nullspace" => dense_nullspace = true,
            "--out" => out_dir = PathBuf::from(next_val(&mut it, "--out")),
            "--cpu" => device = Device::Cpu,
            other => die_usage(&format!("unknown option {other:?}")),
        }
    }
    if let Err(e) = hp.validate() {
        die_usage(&e.to_string());
    }
    let Some(model) = model else {
        die_usage("implant requires --model, --axioms, and --load-cov");
    };
    let Some(axioms_path) = axioms_path else {
        die_usage("implant requires --axioms <jsonl>");
    };
    let Some(load_cov) = load_cov else {
        die_usage("wsp-implant: requires --load-cov <path.cov>");
    };
    let raw = std::fs::read_to_string(&axioms_path)
        .unwrap_or_else(|e| die_usage(&format!("failed to read --axioms: {e}")));
    let axioms = parse_kv_axioms_jsonl(&raw, "--axioms", &axioms_path)
        .unwrap_or_else(|e| die_usage(&e.to_string()));
    if let Some(sp) = session_state.as_deref() {
        let out_edits = out_dir.join("edits.json");
        let guards = [axioms_path.as_path(), load_cov.as_path(), out_edits.as_path()];
        if let Err(e) = check_write_destination(sp, &guards) {
            die_usage(&e.to_string());
        }
        if std::fs::symlink_metadata(&out_edits).is_ok_and(|md| md.file_type().is_symlink()) {
            die_usage(&format!(
                "refusing to write WSP state/cov to symlink or non-regular path: {}",
                out_edits.display()
            ));
        }
    }
    ImplantArgs {
        model,
        axioms_path,
        axioms,
        load_cov,
        session_state,
        routed_experts_only,
        target,
        hp,
        max_kl,
        max_nll_drift,
        budget,
        top_cols,
        dense_nullspace,
        out_dir,
        device,
    }
}

pub fn run(args: &ImplantArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    let (mut model, _) = load_wsp_model(&args.model, args.device, false, offload)?;
    check_predown_axiom_supported(&model)?;
    let cov = CovCacheReader::open(&args.load_cov)?;
    let w0_sha = model
        .w0_identity()
        .ok_or_else(|| Error::Unsupported(MISSING_W0_IDENTITY_ERR.into()))?
        .w0_sha256
        .clone();
    cov.verify_w0_sha256(&w0_sha)?;

    let out_path = args.out_dir.join("edits.json");
    if args.session_state.is_some()
        && std::fs::symlink_metadata(&out_path).is_ok_and(|md| md.file_type().is_symlink())
    {
        return Err(Error::InvalidArgument(format!(
            "refusing to write WSP state/cov to symlink or non-regular path: {}",
            out_path.display()
        )));
    }
    let mut report_inputs = vec![args.model.as_path(), args.axioms_path.as_path(), args.load_cov.as_path()];
    report_inputs.extend(offload.ple_shards());
    let mut active_inputs = report_inputs.clone();
    active_inputs.push(out_path.as_path());
    if let Some(sp) = args.session_state.as_deref() {
        check_write_destination(sp, &active_inputs)?;
        report_inputs.push(sp);
    }
    check_write_destination(&out_path, &report_inputs)?;
    let mut axiom_layers: Vec<usize> = args
        .axioms
        .iter()
        .map(|ax| ax.layer)
        .filter(|&l| l < model.layers.len())
        .collect();
    axiom_layers.sort_unstable();
    axiom_layers.dedup();
    let allow_routed = args.routed_experts_only
        || args.target == TargetKind::Moe
        || args.axioms.iter().any(|ax| ax.expert.is_some())
        || axiom_layers.iter().any(|&l| matches!(model.layers[l].mlp, FeedForward::Moe(_)));
    if !axiom_layers.is_empty() {
        let _ = rustymetal::wsp::detach_mapped_float_wsp_targets_for(
            &mut model,
            Some(&axiom_layers),
            false,
            true,
        )?;
    }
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

    let mut upfront_counts: BTreeMap<(usize, Option<usize>), usize> = BTreeMap::new();
    for ax in &args.axioms {
        if ax.layer >= model.layers.len() {
            return Err(Error::InvalidArgument(format!(
                "wsp-implant: layer {} out of range for model with {} layers",
                ax.layer,
                model.layers.len()
            )));
        }
        if matches!(model.layers[ax.layer].mlp, FeedForward::Dense(_)) || ax.expert.is_some() {
            *upfront_counts.entry((ax.layer, ax.expert)).or_insert(0) += 1;
        }
    }
    for count in upfront_counts.into_values() {
        if count > MAX_LOW_RANK {
            return Err(Error::InvalidArgument(format!(
                "wsp-implant: rank r={count} exceeds max {MAX_LOW_RANK}"
            )));
        }
    }

    let mut budget = Budget::new(args.budget);
    // Pin KL/NLL baselines across EVERY distinct `(prompt_tokens, key_pos)` in `args.axioms`.
    type KlBaseline = (Vec<u32>, usize, Vec<f32>, Vec<f64>);
    let mut kl_baselines: Vec<KlBaseline> = Vec::new();
    let mut budget_ok = true;
    for ax in &args.axioms {
        if kl_baselines
            .iter()
            .any(|(toks, pos, _, _)| *pos == ax.key_pos && toks == &ax.prompt_tokens)
        {
            continue;
        }
        if !budget.take(1) {
            budget_ok = false;
            break;
        }
        let (bl, bn) = eval_kl_and_nlls(&model, &ax.prompt_tokens, ax.key_pos)?;
        kl_baselines.push((ax.prompt_tokens.clone(), ax.key_pos, bl, bn));
    }

    let d_model = model.config.hidden_size;
    // Collect per-(layer, expert_opt) `(k_vec, delta_e_vec)` entries via gate-weighted splitting.
    type BucketKey = (usize, Option<usize>);
    type KeyDeltaList = Vec<(Vec<f64>, Vec<f64>)>;
    let mut buckets: BTreeMap<BucketKey, KeyDeltaList> = BTreeMap::new();
    // Pin router baselines to each original `(prompt_tokens, key_pos, layer)`.
    let mut router_baselines: Vec<(Vec<u32>, usize, usize, SparseRouterSeq)> = Vec::new();

    if budget_ok {
        for (rec_idx, ax) in args.axioms.iter().enumerate() {
            let layer = ax.layer;
            let step_cost = 1 + usize::from(model.qwen4.is_some()) + if ax.v_delta_f64.is_none() { 2 } else { 0 };
            if !budget.take(step_cost) {
                budget_ok = false;
                break;
            }
            let taps =
                rustymetal::wsp::probe_mlp_activations(&model, &ax.prompt_tokens, &[layer], Some(&[ax.key_pos]), 1)?;
            if let Some(r_seq) = extract_router_sparse(&taps[0])?
                && !router_baselines
                    .iter()
                    .any(|(toks, pos, l, _)| *l == layer && *pos == ax.key_pos && toks == &ax.prompt_tokens)
            {
                router_baselines.push((ax.prompt_tokens.clone(), ax.key_pos, layer, r_seq));
            }
            let delta: Vec<f64> = if let Some(vd) = &ax.v_delta_f64 {
                if vd.len() != d_model {
                    return Err(Error::InvalidArgument(format!(
                        "axiom {rec_idx} v_delta len {} != {d_model}",
                        vd.len()
                    )));
                }
                vd.clone()
            } else {
                let h_cur = rustymetal::wsp::probe_hidden_states(&model, &ax.prompt_tokens, &[layer])?[0]
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let h_tgt = rustymetal::wsp::probe_hidden_states(&model, &ax.target_prompt_tokens, &[layer])?[0]
                    .try_astype(Dtype::F32)?
                    .to_vec()?;
                let c_row = &h_cur[ax.key_pos * d_model..(ax.key_pos + 1) * d_model];
                let t_row = &h_tgt[ax.target_pos * d_model..(ax.target_pos + 1) * d_model];
                t_row.iter().zip(c_row).map(|(&t, &c)| f64::from(t) - f64::from(c)).collect()
            };

            let delta = if model.qwen4.is_some() {
                let pulled = rustymetal::qwen4::probe_ffn_pullback(&model, &ax.prompt_tokens, layer, &[ax.key_pos], &delta)?;
                super::common::mean_vec_f64(&pulled)?
            } else {
                delta
            };
            match &taps[0].kind {
                MlpActivationKind::Dense { act } => {
                    if args.target == TargetKind::Moe {
                        return Err(Error::InvalidArgument(format!(
                            "wsp-implant: layer {layer} is dense, expected MoE"
                        )));
                    }
                    let k_vec: Vec<f64> =
                        act.try_astype(Dtype::F32)?.to_vec()?.into_iter().map(f64::from).collect();
                    buckets.entry((layer, None)).or_default().push((k_vec, delta));
                }
                MlpActivationKind::Moe { idx, weights, expert_act, .. } => {
                    let idx_u32 = idx.to_bits()?;
                    let w_f32 = weights.try_astype(Dtype::F32)?.to_vec()?;
                    let act_f32 = expert_act.try_astype(Dtype::F32)?.to_vec()?;
                    let d_ff_exp = expert_act.shape()[2];
                    let splits = distribute_implant_delta_t0(
                        &delta,
                        &idx_u32,
                        &w_f32,
                        layer,
                        rec_idx,
                        ax.key_pos,
                    )?;
                    let mut matched_explicit = ax.expert.is_none();
                    for sp in splits {
                        if let Some(want_e) = ax.expert {
                            if want_e != sp.expert {
                                continue;
                            }
                            matched_explicit = true;
                        }
                        let k_vec: Vec<f64> = act_f32[sp.slot * d_ff_exp..(sp.slot + 1) * d_ff_exp]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect();
                        buckets.entry((layer, Some(sp.expert))).or_default().push((k_vec, sp.delta));
                    }
                    if let Some(want_e) = ax.expert
                        && !matched_explicit
                    {
                        return Err(Error::InvalidArgument(format!(
                            "wsp-implant: expert {want_e} was not routed with positive weight at layer {layer} pos {}",
                            ax.key_pos
                        )));
                    }
                }
                MlpActivationKind::Gemma4Parallel { .. } => {
                    return Err(Error::Unsupported(
                        "wsp-nullspace: axiom is pre-down output; post-norm and down_exps_scale targets are refused".into(),
                    ));
                }
            }
        }
    }

    let mut accepted_any = false;
    let mut last_kl = 0.0_f64;

    // Validate ranks upfront and reserve full post-edit guard budget BEFORE mutating weights.
    for items in buckets.values() {
        let rank = items.len();
        if rank > MAX_LOW_RANK {
            return Err(Error::InvalidArgument(format!(
                "wsp-implant: rank r={rank} exceeds max {MAX_LOW_RANK}"
            )));
        }
    }
    let guard_cost = kl_baselines.len() + router_baselines.len();
    if budget_ok && !buckets.is_empty() && budget.take(guard_cost) {
        session.snapshot();
        let apply_res: Result<(bool, f64)> = (|| {
            for ((layer, exp_opt), items) in buckets {
                let rank = items.len();
                let d_ff = items[0].0.len();
                let mut k1_mat = vec![0.0_f64; d_ff * rank];
                let mut v_delta = vec![0.0_f64; d_model * rank];
                let mut k1_vecs = Vec::with_capacity(rank);
                for (a, (kv, dv)) in items.into_iter().enumerate() {
                    for j in 0..d_ff {
                        k1_mat[j * rank + a] = kv[j];
                    }
                    for m in 0..d_model {
                        v_delta[m * rank + a] = dv[m];
                    }
                    k1_vecs.push(kv);
                }
                let (key, tk_name) = match exp_opt {
                    Some(e) => (TargetKey::MoeDown(layer, e), "moe_down"),
                    None => (TargetKey::DenseMlp(layer), "dense_mlp"),
                };
                let cols_opt = if args.dense_nullspace {
                    None
                } else {
                    Some(select_top_key_cols(&k1_mat, d_ff, rank, args.top_cols))
                };
                let gram = cov.load_entry(layer, tk_name, exp_opt, d_ff)?;
                let c0 = prepare_and_factor_c0_t0(
                    &gram,
                    cols_opt.as_deref(),
                    session.committed_keys(key),
                    &args.hp,
                    1,
                )?;
                let factors = solve_regime2_woodbury_t0(
                    &c0,
                    None,
                    &k1_mat,
                    &v_delta,
                    cols_opt.as_deref(),
                    d_model,
                    d_ff,
                    rank,
                    1,
                )?;
                let op = match exp_opt {
                    Some(e) => EditOp::AddExpertLowRank {
                        layer,
                        target: ExpertTarget::MoeDown,
                        expert: e,
                        cols: cols_opt,
                        rank: factors.rank,
                        u_f64: factors.u_f64,
                        v_f64: factors.v_f64,
                    },
                    None => EditOp::AddLowRank {
                        layer,
                        target: ColumnTarget::DenseMlp,
                        cols: cols_opt,
                        rank: factors.rank,
                        u_f64: factors.u_f64,
                        v_f64: factors.v_f64,
                    },
                };
                session.apply(&mut model, &op)?;
                session.push_committed_keys(key, k1_vecs)?;
            }

            // Evaluate T0 guards across EVERY record anchor and pinned `(prompt, key_pos, layer)`
            // router baseline inside the same rollback-on-error boundary.
            let mut ok = true;
            let mut worst_kl = 0.0_f64;
            for (prompt_tokens, key_pos, base_logits, base_seq_nlls) in &kl_baselines {
                let (edit_logits, edit_seq_nlls) = eval_kl_and_nlls(&model, prompt_tokens, *key_pos)?;
                let kl_rep = check_kl_guard_t0(base_logits, &edit_logits, args.max_kl)?;
                if kl_rep.kl > worst_kl {
                    worst_kl = kl_rep.kl;
                }
                let nll_ok =
                    if base_seq_nlls.len() >= 2 && edit_seq_nlls.len() == base_seq_nlls.len() {
                        let mid = base_seq_nlls.len() / 2;
                        let nd = base_nll_drift_from_slices_t0(
                            &base_seq_nlls[..mid],
                            &base_seq_nlls[mid..],
                            &edit_seq_nlls[..mid],
                            &edit_seq_nlls[mid..],
                            args.max_nll_drift,
                        )?;
                        nd.passed
                    } else {
                        true
                    };
                if !kl_rep.passed || !nll_ok {
                    ok = false;
                    break;
                }
            }

            if ok {
                for (prompt_tokens, key_pos, layer, base_r) in &router_baselines {
                    if !matches!(model.layers[*layer].mlp, FeedForward::Moe(_)) {
                        continue;
                    }
                    let nt =
                        rustymetal::wsp::probe_mlp_activations(&model, prompt_tokens, &[*layer], Some(&[*key_pos]), 1)?;
                    if let Some(nr) = extract_router_sparse(&nt[0])?
                        && !moe_router_drift_t0(base_r, &nr)?.passes(&RouterDriftConfig::default())?
                    {
                        ok = false;
                        break;
                    }
                }
            }
            Ok((ok, worst_kl))
        })();
        match apply_res {
            Ok((true, worst_kl)) => {
                last_kl = worst_kl;
                let _ = session.commit();
                accepted_any = true;
            }
            Ok((false, worst_kl)) => {
                last_kl = worst_kl;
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
        (
            "ops".into(),
            session_doc
                .get("ops")
                .cloned()
                .unwrap_or_else(|| Json::Array(Vec::new())),
        ),
        ("session".into(), session_doc),
    ]);
    rustymetal::wsp::write_atomic_file(&out_path, "edits", out_doc.to_json().as_bytes(), &report_inputs)?;
    if let Some(sp) = args.session_state.as_deref()
        && accepted_any
        && session.open_snapshots() == 0
    {
        session.save_state_with_active_inputs(&model, sp, &active_inputs)?;
    }
    println!("{}", out_path.display());
    Ok(())
}
