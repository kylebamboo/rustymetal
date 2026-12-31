//! Sparse MoE Auto-Extent trainer (`extent step`): LEGO + 65-way KL + anchor loss, F32 master
//! AdamW (omitting off-tape `exp_probs_b`), host post-forward `exp_probs_b` update, write-once
//! `RMSTREAM` v1 `0..L_start` prefix streaming, Stream #4 resident preflight (`22*N_bf16 + 20*N_f32`),
//! and atomic generation commit with T0 Core-drift exit-30 rollback
//! (`approved-spec.md` §§1, 3.3, 4, 5, 6, 8.1, 8.4; `docs/FP_CONTRACT_EXTENT.md`).

use super::exam::{CoreDriftReport, CoreDriftThresholds, evaluate_core_drift_t0};
use super::forward::{
    PrefixResumeState, check_gemma4_yoco_prefix_cache, forward_with_extent_overlay,
};
use super::loss::{DEFAULT_LAMBDA_FEAT, DEFAULT_LAMBDA_MARGIN, DEFAULT_LAMBDA_ROUTER};
use super::preflight::{ExtentTrainingInputs, estimate_extent_training_need, router_wired_bytes};
use super::receipt::{EXIT_OK, EXIT_ROLLED_BACK, EXIT_STAGED, StepReceipt};
use super::rmstream::{DEFAULT_HALF_BUF_BYTES, RmStreamReader};
use super::rmtc::{RmtcFile, parse_sha256_bytes, read_rmtc_file};
use super::staging::{
    RollbackPending, StagingDir, atomic_write_file, check_duplicate_doc_sha256,
    snapshot_for_rollback,
};
use super::compat::{inspect_backward_quant_formats, verify_trainable_core_layers};
use super::study::{
    StagingAuxMeta, encode_open_weights_safetensors, ensure_exact_mode,
    load_open_weights_safetensors,
};
use super::trainer_io::{
    build_optim_step, encode_optim_safetensors, ensure_prefix_stream_file, finalize_optim_step,
    flatten_trainable_masters_and_leaves, load_optim_safetensors, run_one_optim_step,
};
use super::{core_fingerprint_sha256, open_nofollow_regular, sha256_open_file};
use crate::nn::LlamaModel;
use crate::optim::AdamW;
use crate::preflight::{Level, probe, probe_cpu};
use crate::tokenizer::Tokenizer;
use crate::{Array, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Configuration for one `extent step` call.
#[derive(Clone, Debug)]
pub struct ExtentStepOptions {
    pub doc_ids: Vec<String>,
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub lambda_margin: f32,
    pub lambda_feat: f32,
    pub lambda_router: f32,
    pub grad_checkpoint: usize,
    pub l_start_override: Option<usize>,
    pub no_prefix_cache: bool,
    pub allow_t2_quant_backward: bool,
    pub fast_train: bool,
    pub skip_preflight: bool,
    pub optimizer_offload_requested: bool,
    pub half_buf_bytes: usize,
    pub drift: CoreDriftThresholds,
}

impl Default for ExtentStepOptions {
    fn default() -> Self {
        Self {
            doc_ids: Vec::new(),
            epochs: 1,
            lr: 1e-4,
            weight_decay: 0.0,
            lambda_margin: DEFAULT_LAMBDA_MARGIN,
            lambda_feat: DEFAULT_LAMBDA_FEAT,
            lambda_router: DEFAULT_LAMBDA_ROUTER,
            grad_checkpoint: 1,
            l_start_override: None,
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            fast_train: false,
            skip_preflight: false,
            optimizer_offload_requested: false,
            half_buf_bytes: DEFAULT_HALF_BUF_BYTES,
            drift: CoreDriftThresholds::default(),
        }
    }
}

/// Outcome of [`run_extent_step`], including receipt, warnings, and rollback message.
#[derive(Clone, Debug)]
pub struct StepOutcome {
    pub receipt: StepReceipt,
    pub warnings: Vec<String>,
    pub rollback_stderr: Option<String>,
}

/// Host post-forward ascending-ID update for LFM2 `exp_probs_b.extent` (`docs/FP_CONTRACT_EXTENT.md` §5):
/// - `ΔE == 1`: pinned at `+0.0`.
/// - `ΔE > 1`: `b = f32(f64(b) + 0.001_f64 * sign(f64(top_k)/f64(E_concat) - f64(count)/f64(T)))`.
///
/// Refuses non-finite output without writing (exit `2`).
pub fn update_lfm2_exp_probs_b_host(
    current: &[f32],
    routed_ids: &[u32],
    e_core: usize,
    top_k: usize,
    n_tokens: usize,
) -> Result<Vec<f32>> {
    let delta_e = current.len();
    if delta_e == 0 {
        return Ok(Vec::new());
    }
    if delta_e == 1 {
        return Ok(vec![0.0_f32]);
    }
    if n_tokens == 0 {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let e_concat = e_core.saturating_add(delta_e);
    let mut counts = vec![0usize; delta_e];
    for &id in routed_ids {
        let u = id as usize;
        if u >= e_core && u < e_concat {
            counts[u - e_core] += 1;
        }
    }
    let target_frac = (top_k as f64) / (e_concat as f64);
    let t_f64 = n_tokens as f64;
    let mut next = Vec::with_capacity(delta_e);
    for (i, &b) in current.iter().enumerate() {
        if !b.is_finite() {
            return Err(Error::InvalidArgument(
                "extent step: exp_probs_b update produced a non-finite bias".into(),
            ));
        }
        let obs_frac = (counts[i] as f64) / t_f64;
        let diff = target_frac - obs_frac;
        let sgn = if diff > 0.0 {
            1.0_f64
        } else if diff < 0.0 {
            -1.0_f64
        } else {
            0.0_f64
        };
        let updated = (f64::from(b) + 0.001_f64 * sgn) as f32;
        if !updated.is_finite() {
            return Err(Error::InvalidArgument(
                "extent step: exp_probs_b update produced a non-finite bias".into(),
            ));
        }
        next.push(updated);
    }
    Ok(next)
}

/// Execute one atomic, drift-guarded `extent step` (`approved-spec.md` §§1, 4, 5, 6, 8.1).
pub fn run_extent_step(
    model: &mut LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    workspace_dir: &Path,
    opts: &ExtentStepOptions,
) -> Result<StepOutcome> {
    ensure_exact_mode(model, "step")?;
    if opts.fast_train {
        if model.device != crate::Device::Gpu {
            return Err(Error::InvalidArgument(
                "extent step: --fast-train requires Device::Gpu".into(),
            ));
        }
        if !crate::context()?.caps.simdgroup_f16_f32 {
            return Err(Error::InvalidArgument(
                "extent step: --fast-train requires simdgroup_f16_f32 GPU support".into(),
            ));
        }
    }
    if opts.optimizer_offload_requested {
        return Err(Error::Unsupported(
            "extent: REFUSED: optimizer state offload/swapping is unsupported (Stream #4 must remain resident)".into(),
        ));
    }
    if opts.epochs == 0 {
        return Err(Error::InvalidArgument("extent step: epochs must be >= 1".into()));
    }
    opts.drift.validate()?;
    for (name, val) in [
        ("lr", opts.lr),
        ("weight_decay", opts.weight_decay),
        ("lambda_margin", opts.lambda_margin),
        ("lambda_feat", opts.lambda_feat),
        ("lambda_router", opts.lambda_router),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(Error::InvalidArgument(format!("extent step: {name} must be finite >= 0")));
        }
    }

    let mut warnings = Vec::new();
    let (mut staging, recovered) = StagingDir::open_exclusive(workspace_dir)?;
    if let Some(msg) = recovered {
        warnings.push(msg);
    }
    let core_fp = core_fingerprint_sha256(core_model_path)?;
    if staging.manifest.core_fingerprint_sha256 != core_fp {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: core fingerprint mismatch for '{}' (expected {}, core {core_fp})",
            staging.manifest.extent_id, staging.manifest.core_fingerprint_sha256
        )));
    }
    let target_layers = staging.manifest.target_layers.clone();
    let target_usize: Vec<usize> = target_layers.iter().map(|&l| l as usize).collect();
    let _target_quant_fmt =
        verify_trainable_core_layers(model, &target_layers, opts.allow_t2_quant_backward)?;

    let l_start = opts.l_start_override.unwrap_or(target_usize[0]);
    if l_start > target_usize[0] {
        return Err(Error::InvalidArgument(format!(
            "extent step: l_start ({l_start}) cannot exceed first target layer {}",
            target_usize[0]
        )));
    }
    let bw_quant = inspect_backward_quant_formats(model, l_start);
    let effective_fast_train = opts.fast_train && bw_quant.has_t1;
    if opts.fast_train && !bw_quant.has_t1 {
        warnings.push(
            "warning: extent: --fast-train requested without any T1-backed quantized Core layers (Q4_K/Q4_0/MXFP4); falling back to exact mode".into(),
        );
    }
    let warn_t2_fmt = if effective_fast_train {
        bw_quant.first_non_t1
    } else {
        bw_quant.first_any
    };
    if let Some(fmt) = warn_t2_fmt {
        let label = fmt.name().to_ascii_uppercase();
        warnings.push(format!(
            "warning: extent: using T2 scalar GgufMatmulT backward on {label} Core; expect reduced step throughput"
        ));
    }
    check_gemma4_yoco_prefix_cache(model, l_start, opts.no_prefix_cache)?;

    let aux = StagingAuxMeta::load(workspace_dir)?;
    let core_fp_bytes = parse_sha256_bytes(&core_fp)?;

    let existing_set: std::collections::BTreeSet<&str> =
        staging.manifest.doc_sha256s.iter().map(String::as_str).collect();
    let doc_shas: Vec<String> = if opts.doc_ids.is_empty() {
        aux.doc_id_to_sha256
            .values()
            .filter(|h| !existing_set.contains(h.as_str()))
            .cloned()
            .collect()
    } else {
        opts.doc_ids
            .iter()
            .map(|id| {
                aux.doc_id_to_sha256.get(id).cloned().ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "extent step: doc_id {id:?} has no cached teacher file (run cache-teacher first)"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?
    };
    if doc_shas.is_empty() {
        return Err(Error::InvalidArgument("extent step: no scored tokens".into()));
    }
    let existing_refs: Vec<(&str, &str)> = staging
        .manifest
        .doc_sha256s
        .iter()
        .map(|h| (h.as_str(), staging.manifest.extent_id.as_str()))
        .collect();
    let mut batch_seen = std::collections::BTreeSet::new();
    for sha in &doc_shas {
        check_duplicate_doc_sha256(sha, &existing_refs)?;
        if !batch_seen.insert(sha.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: duplicate doc_sha256 {sha} already present in current batch"
            )));
        }
    }
    let mut rmtcs: Vec<RmtcFile> = Vec::with_capacity(doc_shas.len());
    for sha in &doc_shas {
        let p = workspace_dir.join("teacher_cache").join(format!("{sha}.rmtc"));
        let doc_bytes = parse_sha256_bytes(sha)?;
        rmtcs.push(read_rmtc_file(&p, Some(&core_fp_bytes), Some(&doc_bytes), None)?);
    }

    let weights_path = workspace_dir.join(&staging.manifest.weights_file);
    let mut open_layers = load_open_weights_safetensors(&weights_path, &staging.manifest, model.device)?;
    for op in open_layers.values() {
        let mut leaf_refs = vec![&op.router_w, &op.router_b, &op.gate, &op.up, &op.down];
        if let Some(ref sc) = op.down_exps_scale {
            leaf_refs.push(sc);
        }
        for lv in leaf_refs {
            if lv.ref_count() != 1 {
                return Err(Error::Unsupported(format!(
                    "extent step: trainable leaf has ref_count {} (expected 1)",
                    lv.ref_count()
                )));
            }
        }
    }

    let mut n_bf16 = 0u64;
    let mut n_f32 = 0u64;
    for op in open_layers.values() {
        n_bf16 += (op.gate.size() + op.up.size() + op.down.size()) as u64;
        n_f32 += (op.router_w.size() + op.router_b.size() + op.down_exps_scale.as_ref().map_or(0, Array::size)) as u64;
    }
    if !opts.skip_preflight {
        let facts = match model.device {
            crate::Device::Gpu => probe(),
            crate::Device::Cpu => probe_cpu(),
        };
        let mut router_layers = Vec::with_capacity(open_layers.len());
        let hidden = model.config.hidden_size;
        for (&l, op) in &open_layers {
            let e_core = model
                .sparse_moe_layer_mut(l)
                .map_or(0, |v| v.num_experts());
            router_layers.push((
                e_core,
                op.delta_e,
                hidden,
                op.down_exps_scale.is_some(),
                op.exp_probs_b.is_some(),
            ));
        }
        let max_buf = (model.device == crate::Device::Gpu)
            .then(|| crate::context().ok().map(|c| c.max_buffer_length as u64))
            .flatten();
        let router_bytes = router_wired_bytes(&router_layers, max_buf)?;
        let base_weight_bytes = (model.base_weight_bytes() as u64)
            .saturating_mul(crate::preflight::weight_multiplier());
        let train_in = ExtentTrainingInputs {
            base_weight_bytes,
            router_bytes,
            n_bf16_params: n_bf16,
            n_f32_params: n_f32,
            activation_and_prefix_bytes: (opts.half_buf_bytes as u64).saturating_mul(2),
            vocab_size: model.config.vocab_size as u64,
            pool_bytes: crate::alloc::max_cached_bytes() as u64,
            host_only_bytes: 0,
        };
        let rep = estimate_extent_training_need(&train_in, &facts);
        if matches!(rep.level, Level::Refuse) {
            return Err(Error::Unsupported(format!(
                "preflight: REFUSED: extent training Stream #4 resident need {} B exceeds available budget",
                rep.need.total()
            )));
        }
    }

    let (mut masters, mut leaves, leaf_dtypes, wd_mults) = flatten_trainable_masters_and_leaves(&open_layers)?;
    let mut opt = if let Some(ref opt_file) = staging.manifest.optim_file {
        let (o, restored_m) = load_optim_safetensors(
            &workspace_dir.join(opt_file),
            masters.len(),
            opts.lr,
            opts.weight_decay,
            wd_mults,
            model.device,
        )?;
        masters = restored_m;
        o
    } else {
        AdamW::new(&masters, opts.lr, opts.weight_decay)?.with_wd_mults(wd_mults)?
    };

    // Pre-step atomic rollback snapshot (`rollback/gen-<G>.*` + `rollback/pending.json`).
    let from_gen = staging.manifest.generation;
    let to_gen = from_gen.saturating_add(1);
    let rb_dir = workspace_dir.join("rollback");
    std::fs::create_dir_all(&rb_dir).map_err(|e| Error::Io(format!("extent rollback mkdir: {e}")))?;
    let rb_w_name = format!("gen-{from_gen}.weights.safetensors");
    if rb_dir.join(&rb_w_name).exists() {
        let _ = std::fs::remove_file(rb_dir.join(&rb_w_name));
    }
    if let Some(w) = snapshot_for_rollback(&weights_path, &rb_dir, &rb_w_name)? {
        warnings.push(w);
    }
    let rb_opt_name = if let Some(ref opt_file) = staging.manifest.optim_file {
        let name = format!("gen-{from_gen}.optim.safetensors");
        if rb_dir.join(&name).exists() {
            let _ = std::fs::remove_file(rb_dir.join(&name));
        }
        if let Some(w) = snapshot_for_rollback(&workspace_dir.join(opt_file), &rb_dir, &name)? {
            warnings.push(w);
        }
        Some(name)
    } else {
        None
    };
    let pending = RollbackPending {
        from_gen,
        to_gen,
        weights_file: rb_w_name,
        weights_sha256: staging.manifest.weights_sha256.clone(),
        optim_file: rb_opt_name,
        optim_sha256: staging.manifest.optim_sha256.clone(),
    };
    atomic_write_file(&rb_dir, "pending.json", pending.to_json().as_bytes())?;

    // Compute Core-only anchor baselines on the 16 anchor probes (under `no_grad`, `Exact`).
    let probe_tokens: Vec<Vec<u32>> = aux
        .anchor_probes
        .iter()
        .map(|s| -> Result<Vec<u32>> {
            let mut t = tokenizer.encode(s, true)?;
            if t.len() < 2 {
                t.resize(2, 0);
            }
            Ok(t)
        })
        .collect::<Result<Vec<_>>>()?;
    let empty_ov = BTreeMap::new();
    let mut anchor_h_pre_head: Vec<Array> = Vec::with_capacity(probe_tokens.len());
    let mut anchor_routes: Vec<Vec<(Array, Array)>> = Vec::with_capacity(probe_tokens.len());
    for toks in &probe_tokens {
        let (h, caps, _) = forward_with_extent_overlay(model, toks, None, &empty_ov, &target_usize, false)?;
        let h_norm = model.norm_hidden_for_logits(&h)?;
        let mut to_ev: Vec<&Array> = vec![&h_norm];
        let mut pairs = Vec::with_capacity(caps.len());
        for c in &caps {
            to_ev.push(&c.idx);
            to_ev.push(&c.weights_f32);
        }
        crate::eval(&to_ev)?;
        for c in caps {
            pairs.push((c.idx, c.weights_f32));
        }
        anchor_h_pre_head.push(h_norm);
        anchor_routes.push(pairs);
    }

    // Build write-once `RMSTREAM` v1 prefix cache (`0..L_start`) if enabled and `l_start > 0`.
    let use_prefix_stream = !opts.no_prefix_cache && l_start > 0;
    let stream_path = if use_prefix_stream {
        Some(ensure_prefix_stream_file(
            model,
            workspace_dir,
            core_fp_bytes,
            l_start,
            &doc_shas,
            &rmtcs,
            opts.half_buf_bytes,
        )?)
    } else {
        None
    };

    let prev_ck = model.checkpoint_every;
    let prev_mask = model.checkpoint_mask.take();
    let prev_sac = std::mem::take(&mut model.sac_enabled);
    model.checkpoint_every = opts.grad_checkpoint;
    // Exclude mounted cold sealed extents from proactive prefill prefetch during training
    // (`approved-spec.md` §8.1); restored unconditionally below.
    model.set_moe_exclude_extent_prefetch(true);
    let mut last_kl = 0.0_f32;
    let mut last_margin = 0.0_f32;
    let mut last_anchor = 0.0_f32;

    let step_res: Result<()> = {
        let guard = ExtentTrainGuard { model, prev_ck, prev_mask, prev_sac };
        let model = &mut *guard.model;
        (|| {
        // Opt-in `--fast-train` scopes T1 `simdgroup_matrix` quantized `dX` VJP strictly to
        // training backward when at least one T1-backed quantized format is present; prefix cache,
        // anchor baselines, exam, and T0 drift guards stay Exact.
        let _fast_dx_guard = crate::grad::fast_train_quant_dx_guard(effective_fast_train);
        let mut reader_opt = match stream_path {
            Some((ref spath, skey)) => Some(RmStreamReader::open(
                spath,
                Some(&core_fp_bytes),
                Some(&skey),
                opts.half_buf_bytes,
                model.device,
            )?),
            None => None,
        };
        for _epoch in 0..opts.epochs {
            if let Some(ref mut reader) = reader_opt {
                let mut ctx = (&mut open_layers, &mut masters, &mut leaves, &mut opt);
                reader.stream_epoch_pipelined(
                    &mut ctx,
                    |c, ch| {
                        let rmtc = rmtcs.get(ch.chunk_idx).ok_or_else(|| {
                            Error::Format(format!(
                                "extent: REFUSED: corrupt prefix stream: chunk_idx {} out of range",
                                ch.chunk_idx
                            ))
                        })?;
                        let resume = PrefixResumeState {
                            h: &ch.h,
                            l_start,
                            yoco_donors: &ch.yoco_donors,
                            ple_slice: ch.ple_slice.as_ref(),
                        };
                        build_optim_step(
                            model,
                            c.0,
                            c.1,
                            c.2,
                            &leaf_dtypes,
                            c.3,
                            &rmtc.tokens,
                            Some(&resume),
                            &ch.sup_pos,
                            &ch.records,
                            &target_usize,
                            &probe_tokens,
                            &anchor_h_pre_head,
                            &anchor_routes,
                            opts,
                        )
                    },
                    |c, pending| {
                        let (kl_v, mg_v, an_v) = finalize_optim_step(
                            model,
                            c.0,
                            c.1,
                            c.2,
                            &target_usize,
                            pending,
                        )?;
                        last_kl = kl_v;
                        last_margin = mg_v;
                        last_anchor = an_v;
                        Ok(())
                    },
                )?;
            } else {
                for r in &rmtcs {
                    let (kl_v, mg_v, an_v) = run_one_optim_step(
                        model,
                        &mut open_layers,
                        &mut masters,
                        &mut leaves,
                        &leaf_dtypes,
                        &mut opt,
                        &r.tokens,
                        None,
                        &r.sup_pos,
                        &r.records,
                        &target_usize,
                        &probe_tokens,
                        &anchor_h_pre_head,
                        &anchor_routes,
                        opts,
                    )?;
                    last_kl = kl_v;
                    last_margin = mg_v;
                    last_anchor = an_v;
                }
            }
        }
        Ok(())
        })()
    };
    if let Err(e) = step_res {
        let _ = std::fs::remove_file(rb_dir.join("pending.json"));
        return Err(e);
    }

    // Evaluate T0 Core-drift guards on the 16 anchor probes.
    let drift_eval = evaluate_core_drift_t0(
        model,
        &open_layers,
        &target_usize,
        &probe_tokens,
        &opts.drift,
    );
    let (guard_res, breached) = match drift_eval {
        Ok(rep) => {
            let b = rep.breached_guards.clone();
            (rep, b)
        }
        Err(e) => {
            let rep = CoreDriftReport {
                kl: f64::NAN,
                ppl_rel: f64::NAN,
                router_tv: f64::NAN,
                router_jaccard: f64::NAN,
                router_js: f64::NAN,
                breached_guards: vec![format!("guard_err:{e}")],
            };
            let b = rep.breached_guards.clone();
            (rep, b)
        }
    };

    if !breached.is_empty() {
        let rb_w = rb_dir.join(&pending.weights_file);
        let mut rwf = open_nofollow_regular(&rb_w).map_err(|e| {
            Error::Internal(format!(
                "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
            ))
        })?;
        let (got_sha, _) = sha256_open_file(&mut rwf, &rb_w).map_err(|e| {
            Error::Internal(format!(
                "extent: FATAL: rollback verification failed ({e}); staging left locked for manual recovery"
            ))
        })?;
        if got_sha != pending.weights_sha256 {
            return Err(Error::Internal(format!(
                "extent: FATAL: rollback verification failed (weights sha256 {got_sha} != {}); staging left locked for manual recovery",
                pending.weights_sha256
            )));
        }
        drop(rwf);
        let _ = std::fs::remove_file(rb_dir.join("pending.json"));
        kernels::metal::sys::sync_dir(&rb_dir)
            .map_err(|e| Error::Io(format!("extent rollback dir sync: {e}")))?;
        let rb_msg = format!(
            "extent: ROLLED BACK step gen-{to_gen} -> gen-{from_gen} (exit 30): breached [{}]",
            breached.join(", ")
        );
        let receipt = StepReceipt {
            status: "rolled_back".into(),
            exit_code: EXIT_ROLLED_BACK,
            extent_id: staging.manifest.extent_id.clone(),
            exec_mode: if effective_fast_train { "fast_train".into() } else { "exact".into() },
            generation: from_gen,
            step_seq: staging.manifest.step_seq,
            doc_count: staging.manifest.doc_sha256s.len() as u32,
            seal_at_docs: staging.manifest.seal_at_docs,
            loss_kl: last_kl,
            loss_margin: last_margin,
            loss_anchor: last_anchor,
            lambda_margin: opts.lambda_margin,
            lambda_feat: opts.lambda_feat,
            lambda_router: opts.lambda_router,
            guard_kl: guard_res.kl,
            guard_ppl_rel: guard_res.ppl_rel,
            guard_router_tv: guard_res.router_tv,
            guard_router_jaccard: guard_res.router_jaccard,
            guard_router_js: guard_res.router_js,
            rolled_back: true,
            breached_guards: breached,
            failing_doc_ids: Vec::new(),
        };
        return Ok(StepOutcome {
            receipt,
            warnings,
            rollback_stderr: Some(rb_msg),
        });
    }

    let (w_bytes, w_sha) = encode_open_weights_safetensors(&open_layers)?;
    let w_name = format!("weights.gen-{to_gen}.safetensors");
    atomic_write_file(workspace_dir, &w_name, &w_bytes)?;

    let (o_bytes, o_sha) = encode_optim_safetensors(&opt, &masters)?;
    let o_name = format!("optim.gen-{to_gen}.safetensors");
    atomic_write_file(workspace_dir, &o_name, &o_bytes)?;

    let mut next_manifest = staging.manifest.clone();
    next_manifest.generation = to_gen;
    next_manifest.step_seq = next_manifest.step_seq.saturating_add(1);
    next_manifest.weights_file = w_name;
    next_manifest.weights_sha256 = w_sha;
    next_manifest.optim_file = Some(o_name);
    next_manifest.optim_sha256 = Some(o_sha);
    next_manifest.doc_sha256s.extend(doc_shas);
    next_manifest.exam_passed = false;
    next_manifest.exam_score = None;
    staging.commit_manifest(next_manifest.clone())?;

    let _ = std::fs::remove_file(rb_dir.join("pending.json"));
    kernels::metal::sys::sync_dir(&rb_dir)
        .map_err(|e| Error::Io(format!("extent rollback dir sync: {e}")))?;

    let doc_count = next_manifest.doc_sha256s.len() as u32;
    let (status, exit_code) = if doc_count >= next_manifest.seal_at_docs {
        ("ready".to_owned(), EXIT_OK)
    } else {
        ("staged".to_owned(), EXIT_STAGED)
    };
    let receipt = StepReceipt {
        status,
        exit_code,
        extent_id: next_manifest.extent_id,
        exec_mode: if effective_fast_train { "fast_train".into() } else { "exact".into() },
        generation: next_manifest.generation,
        step_seq: next_manifest.step_seq,
        doc_count,
        seal_at_docs: next_manifest.seal_at_docs,
        loss_kl: last_kl,
        loss_margin: last_margin,
        loss_anchor: last_anchor,
        lambda_margin: opts.lambda_margin,
        lambda_feat: opts.lambda_feat,
        lambda_router: opts.lambda_router,
        guard_kl: guard_res.kl,
        guard_ppl_rel: guard_res.ppl_rel,
        guard_router_tv: guard_res.router_tv,
        guard_router_jaccard: guard_res.router_jaccard,
        guard_router_js: guard_res.router_js,
        rolled_back: false,
        breached_guards: Vec::new(),
        failing_doc_ids: Vec::new(),
    };
    Ok(StepOutcome {
        receipt,
        warnings,
        rollback_stderr: None,
    })
}

struct ExtentTrainGuard<'a> {
    model: &'a mut LlamaModel,
    prev_ck: usize,
    prev_mask: Option<Vec<bool>>,
    prev_sac: bool,
}

impl<'a> ExtentTrainGuard<'a> {
    #[cfg(test)]
    fn enter(model: &'a mut LlamaModel, grad_checkpoint: usize) -> Self {
        let prev_ck = model.checkpoint_every;
        let prev_mask = model.checkpoint_mask.take();
        let prev_sac = std::mem::take(&mut model.sac_enabled);
        model.checkpoint_every = grad_checkpoint;
        model.set_moe_exclude_extent_prefetch(true);
        Self { model, prev_ck, prev_mask, prev_sac }
    }
}

impl Drop for ExtentTrainGuard<'_> {
    fn drop(&mut self) {
        self.model.set_moe_exclude_extent_prefetch(false);
        self.model.checkpoint_every = self.prev_ck;
        self.model.checkpoint_mask = self.prev_mask.take();
        self.model.sac_enabled = self.prev_sac;
    }
}

#[cfg(test)]
mod tests;
